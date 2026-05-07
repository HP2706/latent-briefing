"""Small chz entrypoint for checking nested experiment overrides."""

from pathlib import Path

import chz

from latent_briefing.config import (
    CompactionConfig,
    DataConfig,
    EvalConfig,
    ExperimentConfig,
    ExtraConfig,
    ModelConfig,
    OrchestratorConfig,
    OutputConfig,
)


def main(
    schema_version: int = 2,
    model: ModelConfig = ModelConfig(),
    data: DataConfig = DataConfig(),
    orchestrator: OrchestratorConfig = OrchestratorConfig(),
    compaction: CompactionConfig = CompactionConfig(),
    eval: EvalConfig = EvalConfig(),
    output: OutputConfig = OutputConfig(),
    extra: ExtraConfig = ExtraConfig(),
) -> None:
    config = ExperimentConfig(
        schema_version=schema_version,
        model=model,
        data=data,
        orchestrator=orchestrator,
        compaction=compaction,
        eval=eval,
        output=output,
        extra=extra,
    )
    output_path = Path("results") / "resolved_config.json"
    config.write_json(output_path)
    print(output_path)


if __name__ == "__main__":
    chz.entrypoint(main)
