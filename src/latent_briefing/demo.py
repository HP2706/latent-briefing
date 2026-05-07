"""Small runnable demo for task-guided shared-mask compaction."""

import argparse
import time

import torch
from torch import Tensor

from latent_briefing.am_reference import attention_matching_compact, compact_attention_output
from latent_briefing.attention import rms_attention_scores
from latent_briefing.cache import KVCache
from latent_briefing.masking import global_position_scores, mad_threshold_mask


def run_synthetic(threshold: float = 0.0) -> dict[str, float]:
    torch.manual_seed(7)
    layers, heads, seq_len, dim, query_tokens = 2, 3, 48, 16, 6
    keys = torch.randn(layers, heads, seq_len, dim)
    values = torch.randn(layers, heads, seq_len, dim)
    queries = torch.randn(layers, heads, query_tokens, dim)
    queries[:, :, :, :] += keys[:, :, 12:13, :] * 0.35
    cache = KVCache(keys=keys, values=values)

    start = time.perf_counter()
    per_head_scores = rms_attention_scores(queries, keys)
    scores = global_position_scores(per_head_scores)
    mask = mad_threshold_mask(scores, threshold=threshold, min_keep=4)
    compact = attention_matching_compact(queries, cache, mask, ridge=1e-2)
    output = compact_attention_output(queries, compact)
    elapsed = time.perf_counter() - start

    full_attention = torch.softmax(torch.einsum("lhqd,lhsd->lhqs", queries, keys) / (dim**0.5), dim=-1)
    full_output = torch.einsum("lhqs,lhsd->lhqd", full_attention, values)
    mse = torch.mean((full_output - output).square()).item()
    kept = int(compact.positions.numel())
    return {
        "mse": mse,
        "kept_tokens": float(kept),
        "full_tokens": float(seq_len),
        "compaction_ratio": float(kept) / float(seq_len),
        "wall_time_seconds": elapsed,
    }


def _synchronize_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _build_speed_fixture(device: torch.device) -> tuple[Tensor, KVCache, Tensor]:
    torch.manual_seed(17)
    layers, heads, seq_len, dim, query_tokens = 8, 8, 768, 64, 32
    keys = torch.randn(layers, heads, seq_len, dim, device=device)
    values = torch.randn(layers, heads, seq_len, dim, device=device)
    queries = torch.randn(layers, heads, query_tokens, dim, device=device)
    queries = queries + 0.15 * keys[:, :, 128:129, :]
    scores = global_position_scores(rms_attention_scores(queries, keys))
    mask = mad_threshold_mask(scores, threshold=0.0, min_keep=32)
    return queries, KVCache(keys=keys, values=values), mask


def run_speed_benchmark(repeats: int = 3) -> dict[str, float]:
    """Compare shared-mask batched AM against sequential per-head AM solves."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    queries, cache, mask = _build_speed_fixture(device)

    batched_times: list[float] = []
    sequential_times: list[float] = []
    for _ in range(repeats):
        _synchronize_if_needed(device)
        start = time.perf_counter()
        attention_matching_compact(queries, cache, mask, ridge=1e-2)
        _synchronize_if_needed(device)
        batched_times.append(time.perf_counter() - start)

        _synchronize_if_needed(device)
        start = time.perf_counter()
        for layer_index in range(queries.shape[0]):
            for head_index in range(queries.shape[1]):
                head_queries = queries[layer_index : layer_index + 1, head_index : head_index + 1, :, :]
                head_cache = KVCache(
                    keys=cache.keys[layer_index : layer_index + 1, head_index : head_index + 1, :, :],
                    values=cache.values[layer_index : layer_index + 1, head_index : head_index + 1, :, :],
                )
                attention_matching_compact(head_queries, head_cache, mask, ridge=1e-2)
        _synchronize_if_needed(device)
        sequential_times.append(time.perf_counter() - start)

    batched = min(batched_times)
    sequential = min(sequential_times)
    kept_tokens = int(mask.sum().item())
    return {
        "speed_device_cuda": float(device.type == "cuda"),
        "speed_batched_seconds": batched,
        "speed_sequential_seconds": sequential,
        "speedup": sequential / batched,
        "speed_kept_tokens": float(kept_tokens),
        "speed_full_tokens": float(cache.sequence_length),
        "speed_compaction_ratio": float(kept_tokens) / float(cache.sequence_length),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true", help="Run the lightweight synthetic QA-style cache demo.")
    parser.add_argument("--speed", action="store_true", help="Run a shared-mask speed benchmark.")
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    if not args.synthetic and not args.speed:
        raise SystemExit("Choose --synthetic or --speed. Use Modal for model-backed smoke tests.")

    metrics = run_speed_benchmark(repeats=args.repeats) if args.speed else run_synthetic(threshold=args.threshold)
    for key, value in metrics.items():
        print(f"{key}: {value:.6f}")


if __name__ == "__main__":
    main()
