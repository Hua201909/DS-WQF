from pathlib import Path

import yaml


def test_project_protocol_uses_hidden_size_64_and_ten_matched_seeds():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs" / "experiment.yaml").read_text(encoding="utf-8"))
    expected_seeds = [1234, 42, 2024, 3407, 2025, 7, 21, 100, 2023, 2026]
    assert config["training"]["hidden_size"] == 64
    assert config["training"]["seeds"] == expected_seeds
    assert config["tuning"]["seeds"] == expected_seeds
    # The unified release runs all five stations.
    assert len(config["stations"]) == 5
    assert config["stations"][0]["name"] == "GuanYan"

