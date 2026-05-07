import torch

from latent_briefing.cache import KVCache, compact_cache_with_mask, shared_mask_positions


def test_shared_mask_cache_reassembly_preserves_prefix_and_suffix() -> None:
    keys = torch.arange(1 * 1 * 8 * 2, dtype=torch.float32).reshape(1, 1, 8, 2)
    values = keys + 100
    mask = torch.zeros(8, dtype=torch.bool)
    mask[4] = True

    positions = shared_mask_positions(mask, prefix_tokens=2, suffix_tokens=2)
    compact = compact_cache_with_mask(KVCache(keys=keys, values=values), mask, prefix_tokens=2, suffix_tokens=2)

    assert positions.tolist() == [0, 1, 4, 6, 7]
    assert compact.keys.shape == (1, 1, 5, 2)
    assert torch.equal(compact.keys[0, 0, :, 0], keys[0, 0, positions, 0])
    assert torch.equal(compact.values[0, 0, :, 1], values[0, 0, positions, 1])
