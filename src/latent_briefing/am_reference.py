"""Attention Matching reference adapter.

This module implements a small, typed adapter around the algorithmic structure of
Adam Zweiger's AM compaction reference implementation:

    https://github.com/adamzweiger/compaction
    HEAD observed: 2020f6d37940fe013e7e7f1ebf409e5d107c5670
    License: MIT, copyright (c) 2026 Adam Zweiger

The reproduction uses a shared global position mask for all layers and heads, as
described in Ramp's Latent Briefing article, while keeping the AM phases:
selected keys C1, beta correction, and ridge-regressed values C2.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from latent_briefing.cache import KVCache, shared_mask_positions


@dataclass(frozen=True)
class CompactCache:
    """Attention matching compact cache components."""

    c1_keys: Tensor
    beta: Tensor
    c2_values: Tensor
    positions: Tensor


def _attention(queries: Tensor, keys: Tensor) -> Tensor:
    scale = 1.0 / math.sqrt(float(queries.shape[-1]))
    logits = torch.einsum("lhqd,lhkd->lhqk", queries, keys) * scale
    return torch.softmax(logits, dim=-1)


def _beta_from_original_mass(full_attention: Tensor, positions: Tensor, eps: float) -> Tensor:
    kept_mass = torch.index_select(full_attention, dim=-1, index=positions).mean(dim=2)
    beta = torch.log(torch.clamp(kept_mass, min=eps))
    beta = beta - beta.mean(dim=-1, keepdim=True)
    return beta


def _ridge_values(compact_attention: Tensor, target_outputs: Tensor, ridge: float) -> Tensor:
    layers, heads, kept_tokens, _query_tokens = (
        compact_attention.shape[0],
        compact_attention.shape[1],
        compact_attention.shape[3],
        compact_attention.shape[2],
    )
    feature_dim = target_outputs.shape[-1]
    flat_x = compact_attention.reshape(layers * heads, compact_attention.shape[2], kept_tokens)
    flat_y = target_outputs.reshape(layers * heads, target_outputs.shape[2], feature_dim)
    eye = torch.eye(kept_tokens, dtype=flat_x.dtype, device=flat_x.device).expand(layers * heads, -1, -1)
    xt = flat_x.transpose(1, 2)
    lhs = torch.bmm(xt, flat_x) + ridge * eye
    rhs = torch.bmm(xt, flat_y)
    solved = torch.linalg.solve(lhs, rhs)
    return solved.reshape(layers, heads, kept_tokens, feature_dim)


def attention_matching_compact(
    queries: Tensor,
    cache: KVCache,
    mask: Tensor,
    prefix_tokens: int = 0,
    suffix_tokens: int = 0,
    ridge: float = 1e-3,
    eps: float = 1e-6,
) -> CompactCache:
    """Build AM compact cache components using one shared token mask.

    Args:
        queries: Tensor with shape ``[layers, heads, query_tokens, dim]``.
        cache: Full trajectory KV cache.
        mask: Shared boolean mask with shape ``[seq]``.
        prefix_tokens: Always preserve this many leading tokens.
        suffix_tokens: Always preserve this many trailing tokens.
        ridge: Ridge coefficient for C2 value reconstruction.
        eps: Numerical floor for log-mass beta.
    """
    if queries.ndim != 4:
        raise ValueError("queries must have shape [layers, heads, query_tokens, dim]")
    if queries.shape[:2] != cache.keys.shape[:2]:
        raise ValueError("queries and cache must have matching layers and heads")
    if queries.shape[-1] != cache.keys.shape[-1]:
        raise ValueError("queries and cache keys must share head dimension")
    if ridge <= 0:
        raise ValueError("ridge must be positive")

    positions = shared_mask_positions(mask, prefix_tokens=prefix_tokens, suffix_tokens=suffix_tokens)
    if positions.numel() == 0:
        raise ValueError("mask selected no positions")

    c1 = cache.keys[:, :, positions, :]
    full_attention = _attention(queries, cache.keys)
    beta = _beta_from_original_mass(full_attention, positions=positions, eps=eps)
    target_outputs = torch.einsum("lhqs,lhsd->lhqd", full_attention, cache.values)

    scale = 1.0 / math.sqrt(float(queries.shape[-1]))
    compact_logits = torch.einsum("lhqd,lhkd->lhqk", queries, c1) * scale
    compact_attention = torch.softmax(compact_logits + beta[:, :, None, :], dim=-1)
    c2 = _ridge_values(compact_attention, target_outputs, ridge=ridge)
    return CompactCache(c1_keys=c1, beta=beta, c2_values=c2, positions=positions)


def compact_attention_output(queries: Tensor, compact_cache: CompactCache) -> Tensor:
    """Evaluate attention output from compact AM components."""
    scale = 1.0 / math.sqrt(float(queries.shape[-1]))
    logits = torch.einsum("lhqd,lhkd->lhqk", queries, compact_cache.c1_keys) * scale
    attention = torch.softmax(logits + compact_cache.beta[:, :, None, :], dim=-1)
    return torch.einsum("lhqk,lhkd->lhqd", attention, compact_cache.c2_values)
