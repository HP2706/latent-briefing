import torch

from latent_briefing.am_reference import attention_matching_compact, compact_attention_output
from latent_briefing.cache import KVCache


def test_compacted_attention_output_shape_and_finite_values() -> None:
    torch.manual_seed(0)
    queries = torch.randn(2, 2, 5, 8)
    keys = torch.randn(2, 2, 12, 8)
    values = torch.randn(2, 2, 12, 8)
    mask = torch.zeros(12, dtype=torch.bool)
    mask[[1, 4, 8, 10]] = True

    compact = attention_matching_compact(queries, KVCache(keys=keys, values=values), mask, ridge=1e-2)
    output = compact_attention_output(queries, compact)

    assert output.shape == (2, 2, 5, 8)
    assert torch.isfinite(output).all()
    assert compact.c1_keys.shape[2] == 4
    assert compact.beta.shape == (2, 2, 4)
