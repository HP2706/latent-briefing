"""Shared-mask scoring and robust thresholding."""

import torch
from torch import Tensor


def global_position_scores(layer_head_scores: Tensor, head_weights: Tensor | None = None) -> Tensor:
    """Aggregate per-layer/head scores into one global score per position.

    Args:
        layer_head_scores: Tensor with shape ``[layers, heads, seq]``.
        head_weights: Optional tensor with shape ``[layers, heads]``.
    """
    if layer_head_scores.ndim != 3:
        raise ValueError("layer_head_scores must have shape [layers, heads, seq]")

    if head_weights is None:
        weights = torch.ones(
            layer_head_scores.shape[:2],
            dtype=layer_head_scores.dtype,
            device=layer_head_scores.device,
        )
    else:
        if head_weights.shape != layer_head_scores.shape[:2]:
            raise ValueError("head_weights must have shape [layers, heads]")
        weights = head_weights.to(device=layer_head_scores.device, dtype=layer_head_scores.dtype)

    weight_sum = torch.sum(weights)
    if weight_sum <= 0:
        raise ValueError("head_weights must have a positive sum")
    normalized = weights / weight_sum
    return torch.einsum("lh,lhs->s", normalized, layer_head_scores)


def mad_threshold_mask(scores: Tensor, threshold: float, min_keep: int = 1) -> Tensor:
    """Keep positions with ``score > median + threshold * MAD``.

    If the robust threshold keeps fewer than ``min_keep`` positions, the top scoring
    positions are retained to avoid producing an empty compacted cache.
    """
    if scores.ndim != 1:
        raise ValueError("scores must have shape [seq]")
    if min_keep < 0:
        raise ValueError("min_keep must be non-negative")
    if scores.numel() == 0:
        return torch.zeros_like(scores, dtype=torch.bool)

    median = torch.median(scores)
    mad = torch.median(torch.abs(scores - median))
    mask = scores > (median + threshold * mad)
    if int(mask.sum().item()) >= min_keep:
        return mask

    keep_count = min(min_keep, scores.numel())
    indices = torch.topk(scores, k=keep_count).indices
    fallback = torch.zeros_like(scores, dtype=torch.bool)
    fallback[indices] = True
    return fallback
