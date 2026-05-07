"""KV cache containers and shared-mask slicing helpers."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class KVCache:
    """Layer/head-major KV cache used by local compaction routines."""

    keys: Tensor
    values: Tensor

    def __post_init__(self) -> None:
        if self.keys.ndim != 4:
            raise ValueError("keys must have shape [layers, heads, seq, dim]")
        if self.values.ndim != 4:
            raise ValueError("values must have shape [layers, heads, seq, dim]")
        if self.keys.shape[:3] != self.values.shape[:3]:
            raise ValueError("keys and values must share [layers, heads, seq]")

    @property
    def sequence_length(self) -> int:
        return int(self.keys.shape[2])


def shared_mask_positions(mask: Tensor, prefix_tokens: int = 0, suffix_tokens: int = 0) -> Tensor:
    """Return sorted positions selected by a shared mask plus preserved edges."""
    if mask.ndim != 1:
        raise ValueError("mask must have shape [seq]")
    if prefix_tokens < 0 or suffix_tokens < 0:
        raise ValueError("prefix_tokens and suffix_tokens must be non-negative")

    seq_len = int(mask.shape[0])
    keep = mask.clone().to(dtype=torch.bool)
    if prefix_tokens > 0:
        keep[: min(prefix_tokens, seq_len)] = True
    if suffix_tokens > 0:
        keep[max(seq_len - suffix_tokens, 0) :] = True
    return torch.nonzero(keep, as_tuple=False).flatten()


def compact_cache_with_mask(
    cache: KVCache,
    mask: Tensor,
    prefix_tokens: int = 0,
    suffix_tokens: int = 0,
) -> KVCache:
    """Slice keys and values using a global position mask."""
    positions = shared_mask_positions(mask, prefix_tokens=prefix_tokens, suffix_tokens=suffix_tokens)
    return KVCache(keys=cache.keys[:, :, positions, :], values=cache.values[:, :, positions, :])
