"""LongBench v2 selection and result aggregation utilities."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import argparse
import csv
import json

from datasets import load_dataset


@dataclass(frozen=True)
class QuestionResult:
    question_id: str
    condition: str
    threshold: str
    correct: bool
    worker_tokens: int
    total_tokens: int
    compaction_overhead_seconds: float


def select_ramp_conditions(rows: Iterable[dict[str, object]], n_per_condition: int = 42) -> list[dict[str, object]]:
    """Filter LongBench rows into Ramp's three reported conditions.

    Expected row fields are deliberately generic because public LongBench mirrors
    have used different names. The caller should normalize to:
    ``difficulty``, ``context_tokens``, and a stable identifier.
    """
    buckets: dict[str, list[dict[str, object]]] = {
        "easy_lt32k": [],
        "easy_32k_100k": [],
        "hard_lt32k": [],
    }
    for row in rows:
        difficulty = str(row["difficulty"]).lower()
        context_tokens = int(row["context_tokens"])
        if difficulty == "easy" and context_tokens < 32_000:
            buckets["easy_lt32k"].append(row)
        if difficulty == "easy" and 32_000 <= context_tokens <= 100_000:
            buckets["easy_32k_100k"].append(row)
        if difficulty == "hard" and context_tokens < 32_000:
            buckets["hard_lt32k"].append(row)

    selected: list[dict[str, object]] = []
    for condition in ("easy_lt32k", "easy_32k_100k", "hard_lt32k"):
        selected.extend(buckets[condition][:n_per_condition])
    return selected


def select_ramp_length_conditions(rows: Iterable[dict[str, object]], n_per_condition: int = 42) -> list[dict[str, object]]:
    """Select Ramp's reported conditions from native LongBench v2 labels."""
    targets: tuple[tuple[str, str, str], ...] = (
        ("easy_lt32k", "easy", "short"),
        ("easy_32k_100k", "easy", "medium"),
        ("hard_lt32k", "hard", "short"),
    )
    buckets: dict[str, list[dict[str, object]]] = {condition: [] for condition, _difficulty, _length in targets}
    for row in rows:
        difficulty = str(row["difficulty"]).lower()
        length = str(row["length"]).lower()
        for condition, target_difficulty, target_length in targets:
            if difficulty == target_difficulty and length == target_length:
                normalized = dict(row)
                normalized["condition"] = condition
                buckets[condition].append(normalized)

    selected: list[dict[str, object]] = []
    for condition, _difficulty, _length in targets:
        if len(buckets[condition]) < n_per_condition:
            raise ValueError(f"condition {condition} has {len(buckets[condition])} rows, need {n_per_condition}")
        selected.extend(buckets[condition][:n_per_condition])
    return selected


def write_selected_longbench_subset(output_dir: Path, n_per_condition: int = 42) -> dict[str, int | str]:
    dataset = load_dataset("THUDM/LongBench-v2", split="train")
    selected = select_ramp_length_conditions([dict(row) for row in dataset], n_per_condition=n_per_condition)
    output_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = output_dir / "longbench_v2_ramp_subset.jsonl"
    with jsonl_path.open("w") as handle:
        for row in selected:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    counts: dict[str, int] = {}
    for row in selected:
        condition = str(row["condition"])
        counts[condition] = counts.get(condition, 0) + 1
    manifest: dict[str, int | str] = {
        "dataset": "THUDM/LongBench-v2",
        "split": "train",
        "subset_path": str(jsonl_path),
        "total": len(selected),
        "easy_lt32k": counts.get("easy_lt32k", 0),
        "easy_32k_100k": counts.get("easy_32k_100k", 0),
        "hard_lt32k": counts.get("hard_lt32k", 0),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def write_jsonl(results: Iterable[QuestionResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for result in results:
            handle.write(json.dumps(result.__dict__, sort_keys=True) + "\n")


def aggregate_results(results: Iterable[QuestionResult]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[QuestionResult]] = {}
    for result in results:
        key = (result.condition, result.threshold)
        if key not in grouped:
            grouped[key] = []
        grouped[key].append(result)

    rows: list[dict[str, object]] = []
    for key, values in sorted(grouped.items()):
        condition, threshold = key
        count = len(values)
        accuracy = sum(1 for value in values if value.correct) / count
        worker_tokens = sorted(value.worker_tokens for value in values)
        total_tokens = sorted(value.total_tokens for value in values)
        overhead = sorted(value.compaction_overhead_seconds for value in values)
        median_index = count // 2
        rows.append(
            {
                "condition": condition,
                "threshold": threshold,
                "n": count,
                "accuracy": accuracy,
                "median_worker_tokens": worker_tokens[median_index],
                "median_total_tokens": total_tokens[median_index],
                "median_overhead_seconds": overhead[median_index],
            }
        )
    return rows


def write_aggregate_csv(rows: Iterable[dict[str, object]], path: Path) -> None:
    rows_list = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows_list:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_list[0].keys()))
        writer.writeheader()
        writer.writerows(rows_list)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results/longbench_selection"))
    parser.add_argument("--n-per-condition", type=int, default=42)
    args = parser.parse_args()
    manifest = write_selected_longbench_subset(args.output_dir, n_per_condition=args.n_per_condition)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
