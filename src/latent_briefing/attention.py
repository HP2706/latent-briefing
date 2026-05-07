"""Attention-derived relevance scores."""

import math

import torch
from torch import Tensor


def rms_attention_scores(queries: Tensor, keys: Tensor, scale: float | None = None) -> Tensor:
    """Return per-key RMS attention scores.

    Args:
        queries: Tensor with shape ``[layers, heads, query_tokens, dim]``.
        keys: Tensor with shape ``[layers, heads, key_tokens, dim]``.
        scale: Optional dot-product scale. Defaults to ``1 / sqrt(dim)``.

    Returns:
        Tensor with shape ``[layers, heads, key_tokens]``.
    """
    if queries.ndim != 4:
        raise ValueError("queries must have shape [layers, heads, query_tokens, dim]")
    if keys.ndim != 4:
        raise ValueError("keys must have shape [layers, heads, key_tokens, dim]")
    if queries.shape[0] != keys.shape[0] or queries.shape[1] != keys.shape[1]:
        raise ValueError("queries and keys must have matching layers and heads")
    if queries.shape[3] != keys.shape[3]:
        raise ValueError("queries and keys must have the same head dimension")

    dot_scale = scale if scale is not None else 1.0 / math.sqrt(float(queries.shape[-1]))
    logits = torch.einsum("lhqd,lhkd->lhqk", queries, keys) * dot_scale
    attention = torch.softmax(logits, dim=-1)
    return torch.sqrt(torch.mean(attention.square(), dim=2))
