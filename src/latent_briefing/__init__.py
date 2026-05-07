"""Latent Briefing reproduction utilities."""

from latent_briefing.am_reference import CompactCache, attention_matching_compact
from latent_briefing.attention import rms_attention_scores
from latent_briefing.cache import KVCache, compact_cache_with_mask, shared_mask_positions
from latent_briefing.config import ExperimentConfig
from latent_briefing.masking import global_position_scores, mad_threshold_mask

__all__ = [
    "CompactCache",
    "ExperimentConfig",
    "KVCache",
    "attention_matching_compact",
    "compact_cache_with_mask",
    "global_position_scores",
    "mad_threshold_mask",
    "rms_attention_scores",
    "shared_mask_positions",
]
