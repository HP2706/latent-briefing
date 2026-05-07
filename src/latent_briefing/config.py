"""Nested experiment configuration."""

from pathlib import Path
from typing import Any

import chz


@chz.chz
class ModelConfig:
    worker_model: str = "Qwen/Qwen3-14B"
    smoke_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    dtype: str = "bfloat16"


@chz.chz
class DataConfig:
    dataset_name: str = "THUDM/LongBench-v2"
    easy_short_n: int = 42
    easy_medium_n: int = 42
    hard_short_n: int = 42
    max_short_tokens: int = 32_000
    max_medium_tokens: int = 100_000


@chz.chz
class OrchestratorConfig:
    provider: str = "openrouter"
    model: str = "anthropic/claude-sonnet-4.5"
    temperature: float = 0.0


@chz.chz
class CompactionConfig:
    thresholds: tuple[float, ...] = (-1.0, 0.0, 1.0, 2.0)
    prefix_tokens: int = 0
    suffix_tokens: int = 0
    ridge: float = 1e-3
    min_keep: int = 1


@chz.chz
class EvalConfig:
    run_baseline: bool = True
    max_questions: int | None = None
    seed: int = 13


@chz.chz
class OutputConfig:
    run_name: str = "latent-briefing"
    wandb_project: str = "latent-briefing"
    output_dir: str = "/vol/latent-briefing/results"
    upload_to_hf: bool = False


@chz.chz
class ExtraConfig:
    notes: str = ""


@chz.chz
class ExperimentConfig:
    schema_version: int = 2
    model: ModelConfig = chz.field(default_factory=ModelConfig)
    data: DataConfig = chz.field(default_factory=DataConfig)
    orchestrator: OrchestratorConfig = chz.field(default_factory=OrchestratorConfig)
    compaction: CompactionConfig = chz.field(default_factory=CompactionConfig)
    eval: EvalConfig = chz.field(default_factory=EvalConfig)
    output: OutputConfig = chz.field(default_factory=OutputConfig)
    extra: ExtraConfig = chz.field(default_factory=ExtraConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model": {
                "worker_model": self.model.worker_model,
                "smoke_model": self.model.smoke_model,
                "dtype": self.model.dtype,
            },
            "data": {
                "dataset_name": self.data.dataset_name,
                "easy_short_n": self.data.easy_short_n,
                "easy_medium_n": self.data.easy_medium_n,
                "hard_short_n": self.data.hard_short_n,
                "max_short_tokens": self.data.max_short_tokens,
                "max_medium_tokens": self.data.max_medium_tokens,
            },
            "orchestrator": {
                "provider": self.orchestrator.provider,
                "model": self.orchestrator.model,
                "temperature": self.orchestrator.temperature,
            },
            "compaction": {
                "thresholds": self.compaction.thresholds,
                "prefix_tokens": self.compaction.prefix_tokens,
                "suffix_tokens": self.compaction.suffix_tokens,
                "ridge": self.compaction.ridge,
                "min_keep": self.compaction.min_keep,
            },
            "eval": {
                "run_baseline": self.eval.run_baseline,
                "max_questions": self.eval.max_questions,
                "seed": self.eval.seed,
            },
            "output": {
                "run_name": self.output.run_name,
                "wandb_project": self.output.wandb_project,
                "output_dir": self.output.output_dir,
                "upload_to_hf": self.output.upload_to_hf,
            },
            "extra": {"notes": self.extra.notes},
        }

    def write_json(self, path: Path) -> None:
        import json

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")
