from pathlib import Path

import pytest
import yaml

from dswqf.config import load_config


FEATURES = [
    "\u6c34\u6e29\u2103",
    "pH\u503c\u65e0\u91cf\u7eb2",
    "\u6eb6\u89e3\u6c27mg/L",
    "\u7535\u5bfc\u7387\u03bcs/cm",
    "\u6d4a\u5ea6NTU",
]
TARGET = "\u6eb6\u89e3\u6c27mg/L"


def _base_config():
    return {
        "experiment": {
            "name": "test",
            "output_dir": "results",
            "device": "cpu",
            "models": ["lstm", "dual_space_clean_joint"],
        },
        "data": {
            "feature_columns": FEATURES,
            "target_column": TARGET,
            "id_column": "\u5e8f\u53f7",
            "time_column": None,
            "sequence_length": 4,
            "forecast_horizon": 1,
            "train_ratio": 0.8,
        },
        "training": {"seeds": [1234]},
        "stations": [
            {
                "name": "GuanYan",
                "train_file": "train.xlsx",
                "test_file": "test.xlsx",
            }
        ],
    }


def test_header_based_config_loads(tmp_path):
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(
        yaml.safe_dump(_base_config(), allow_unicode=False),
        encoding="utf-8",
    )
    config = load_config(config_path)
    assert len(config["data"]["feature_columns"]) == 5
    assert config["data"]["target_column"] == TARGET
    assert config["experiment"]["models"] == ["lstm", "dual_space_clean_joint"]


def test_legacy_index_config_has_actionable_error(tmp_path):
    config = _base_config()
    config["data"].pop("feature_columns")
    config["data"].pop("target_column")
    config["data"]["feature_column_indices"] = [1, 2, 3, 4, 5]
    config["data"]["target_column_index"] = 3
    config_path = tmp_path / "legacy.yaml"
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=False),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Legacy index-based data settings"):
        load_config(config_path)


def test_grid_search_requires_ten_unique_seeds(tmp_path):
    config = _base_config()
    seeds = list(range(10))
    config["training"]["seeds"] = seeds
    config["tuning"] = {"enabled": True, "values": [0.01, 0.05], "seeds": seeds}
    config_path = tmp_path / "grid.yaml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=False), encoding="utf-8")
    loaded = load_config(config_path)
    assert loaded["tuning"]["values"] == [0.01, 0.05]
    assert len(loaded["training"]["seeds"]) == 10


def test_grid_search_rejects_non_ten_seeds(tmp_path):
    config = _base_config()
    config["tuning"] = {"enabled": True, "values": [0.01, 0.05], "seeds": [1, 2]}
    config_path = tmp_path / "bad_grid.yaml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=False), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly 10 unique tuning seeds"):
        load_config(config_path)


def test_two_value_three_parameter_grid_has_eight_combinations():
    from dswqf.tuning import PARAMETER_NAMES, grid_parameter_combinations

    combinations = grid_parameter_combinations([0.01, 0.05])
    assert len(combinations) == 8
    assert PARAMETER_NAMES == ("epsilon_f", "epsilon_s", "lambda_s")
    assert combinations[0] == {
        "epsilon_f": 0.01, "epsilon_s": 0.01, "lambda_s": 0.01
    }
    assert combinations[-1] == {
        "epsilon_f": 0.05, "epsilon_s": 0.05, "lambda_s": 0.05
    }


def test_removed_three_term_model_is_not_a_valid_model(tmp_path):
    config = _base_config()
    config["experiment"]["models"] = ["dual_space_three_term"]
    config_path = tmp_path / "removed_model.yaml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=False), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown model IDs"):
        load_config(config_path)


def test_stale_absolute_workbook_paths_fall_back_to_project_data(tmp_path):
    project = tmp_path / "project"
    (project / "configs").mkdir(parents=True)
    (project / "data" / "train").mkdir(parents=True)
    (project / "data" / "test").mkdir(parents=True)
    train = project / "data" / "train" / "GuanYan_train.xlsx"
    test = project / "data" / "test" / "GuanYan_test.xlsx"
    train.write_bytes(b"train")
    test.write_bytes(b"test")
    config = _base_config()
    config["stations"][0]["train_file"] = "/old/machine/data/train/old_train.xlsx"
    config["stations"][0]["test_file"] = "/old/machine/data/test/old_test.xlsx"
    config_path = project / "configs" / "experiment.yaml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=False), encoding="utf-8")
    loaded = load_config(config_path)
    assert Path(loaded["stations"][0]["train_file"]) == train.resolve()
    assert Path(loaded["stations"][0]["test_file"]) == test.resolve()


def test_invalid_experiment_backbone_is_rejected(tmp_path):
    config = _base_config()
    config["experiment"]["backbone"] = "unknown_model"
    config_path = tmp_path / "bad_backbone.yaml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=False), encoding="utf-8")
    with pytest.raises(ValueError, match="experiment.backbone"):
        load_config(config_path)


def test_unknown_training_objective_is_rejected(tmp_path):
    config = _base_config()
    config["experiment"]["backbone"] = "itransformer"
    config["experiment"]["models"] = ["unknown_objective"]
    config_path = tmp_path / "unknown_objective.yaml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=False), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown model IDs"):
        load_config(config_path)
