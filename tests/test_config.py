from latent_briefing.config import ExperimentConfig


def test_config_serialization_includes_schema_version_2() -> None:
    payload = ExperimentConfig().to_dict()

    assert payload["schema_version"] == 2
    assert "model" in payload
    assert "training" not in payload
    assert "data" in payload
    assert "eval" in payload
    assert "output" in payload
