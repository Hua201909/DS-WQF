from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

import yaml


MODEL_IDS = (
    "lstm",
    "bilstm",
    "cnn",
    "timemixer",
    "itransformer",
    "fgsm",
    "parameter_only",
    "fgsm_guided_parameter_only",
    "dual_space_clean_joint",
)

# Backbone IDs select the sequence-to-one network architecture. The remaining
# IDs (fgsm, parameter_only, fgsm_guided_parameter_only, dual_space_clean_joint)
# are training-objective variants that run on top of the experiment's primary
# backbone (the first backbone ID listed in experiment.models).
BACKBONE_IDS = ("lstm", "bilstm", "cnn", "timemixer", "itransformer")


def _normalize_header(value: Any) -> str:
    normalized = unicodedata.normalize("NFKC", str(value))
    return "".join(normalized.split())


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    required_top_level = ("experiment", "data", "training", "stations")
    missing = [key for key in required_top_level if key not in config]
    if missing:
        raise ValueError(f"Missing top-level configuration keys: {missing}")

    experiment = config["experiment"]
    data = config["data"]
    training = config["training"]
    configured_backbone = experiment.get("backbone")
    if configured_backbone is not None and configured_backbone not in BACKBONE_IDS:
        raise ValueError(
            f"experiment.backbone must be one of {list(BACKBONE_IDS)}, got {configured_backbone!r}."
        )

    if not isinstance(config["stations"], list) or not config["stations"]:
        raise ValueError("The stations list must contain at least one station.")

    if int(data.get("forecast_horizon", 1)) != 1:
        raise ValueError(
            "The supplied methods implement sequence-to-one forecasting. "
            "forecast_horizon must be 1 unless all target and model components "
            "are updated for multi-step forecasting."
        )

    legacy_keys = [
        key for key in ("feature_column_indices", "target_column_index")
        if key in data
    ]
    if legacy_keys:
        raise ValueError(
            f"Legacy index-based data settings found in {path}: {legacy_keys}. "
            "This release matches Excel columns by header names. Open "
            "configs/experiment.yaml and replace the old keys with "
            "data.feature_columns and data.target_column. Remove the legacy "
            "keys completely; do not keep both formats."
        )

    feature_columns = data.get("feature_columns")
    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError(
            "data.feature_columns must be a non-empty list of Excel header names."
        )
    feature_columns = [str(name).strip() for name in feature_columns]
    normalized_features = [_normalize_header(name) for name in feature_columns]
    if any(not name for name in normalized_features):
        raise ValueError("Feature column names cannot be empty.")
    if len(normalized_features) != len(set(normalized_features)):
        raise ValueError("Feature column names must be unique after normalization.")
    data["feature_columns"] = feature_columns

    target_column = data.get("target_column")
    if not isinstance(target_column, str) or not target_column.strip():
        raise ValueError("data.target_column must be a non-empty Excel header name.")
    target_column = target_column.strip()
    normalized_target = _normalize_header(target_column)
    if normalized_target not in normalized_features:
        raise ValueError(
            "target_column must also appear in feature_columns so historical "
            "dissolved oxygen can be used as an input feature."
        )
    data["target_column"] = target_column

    for optional_key in ("id_column", "time_column"):
        value = data.get(optional_key)
        if value is not None:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"data.{optional_key} must be a non-empty header name or null."
                )
            value = value.strip()
            normalized_value = _normalize_header(value)
            if normalized_value in normalized_features or normalized_value == normalized_target:
                raise ValueError(
                    f"data.{optional_key} cannot also be an input feature or target column."
                )
            data[optional_key] = value

    if (
        data.get("id_column") is not None
        and data.get("time_column") is not None
        and _normalize_header(data["id_column"])
        == _normalize_header(data["time_column"])
    ):
        raise ValueError("data.id_column and data.time_column must be different columns.")

    if int(data.get("sequence_length", 64)) < 1:
        raise ValueError("data.sequence_length must be greater than zero.")
    if not 0.0 < float(data.get("train_ratio", 0.8)) < 1.0:
        raise ValueError("data.train_ratio must be between zero and one.")

    seeds = [int(seed) for seed in training.get("seeds", [])]
    if not seeds:
        raise ValueError("training.seeds must contain at least one seed.")
    if len(seeds) != len(set(seeds)):
        raise ValueError("Random seeds must be unique.")
    training["seeds"] = seeds

    tuning = config.get("tuning", {})
    if tuning.get("enabled", False):
        values = [float(value) for value in tuning.get("values", [0.01, 0.05])]
        if not values or any(value <= 0 for value in values):
            raise ValueError("tuning.values must contain positive numeric values.")
        if len(values) != len(set(values)):
            raise ValueError("tuning.values must be unique.")
        tuning_seeds = [int(seed) for seed in tuning.get("seeds", seeds)]
        if len(tuning_seeds) != 10 or len(set(tuning_seeds)) != 10:
            raise ValueError("When tuning is enabled, exactly 10 unique tuning seeds are required.")
        if len(seeds) != 10:
            raise ValueError("When tuning is enabled, training.seeds must contain exactly 10 unique seeds for final comparison.")
        tuning["values"] = values
        tuning["seeds"] = tuning_seeds
        config["tuning"] = tuning

    selected_models = experiment.get("models", list(MODEL_IDS))
    if not selected_models:
        raise ValueError("experiment.models must contain at least one model.")
    unknown_models = [model for model in selected_models if model not in MODEL_IDS]
    if unknown_models:
        hint = ""
        if "dual_space_three_term" in unknown_models:
            hint = (
                " The three-branch model ID is historical and is not supported "
                "by this two-branch release. For the current DS-WQF method, use "
                "'dual_space_clean_joint' in configs/experiment.yaml. Do not use "
                "previous_results_pre_revision/resolved_config.yaml for new runs."
            )
        raise ValueError(
            f"Unknown model IDs in configuration {path}: {unknown_models}. "
            f"Available models: {list(MODEL_IDS)}.{hint}"
        )

    station_names = []
    for station in config["stations"]:
        for key in ("name", "train_file", "test_file"):
            if not station.get(key):
                raise ValueError(f"Station configuration is missing '{key}': {station}")

        name = str(station["name"])
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError(
                "Station names must use ASCII letters, digits, dots, underscores, or hyphens."
            )
        station_names.append(name)

    if len(station_names) != len(set(station_names)):
        raise ValueError("Station names must be unique.")

    config_dir = path.parent
    project_root = config_dir.parent
    for station in config["stations"]:
        station_name = str(station["name"])
        for key in ("train_file", "test_file"):
            source = Path(station[key]).expanduser()
            kind = "train" if key == "train_file" else "test"
            canonical = project_root / "data" / kind / f"{station_name}_{kind}.xlsx"

            if source.is_absolute():
                resolved = source.resolve()
            else:
                resolved = (project_root / source).resolve()

            # Portability fallback: if a config still contains an absolute path
            # from another machine, use the bundled station-specific workbook.
            if not resolved.is_file() and canonical.is_file():
                resolved = canonical.resolve()
            elif not resolved.is_file():
                # Also try the original basename inside this project's data folder.
                local_basename = project_root / "data" / kind / source.name
                if local_basename.is_file():
                    resolved = local_basename.resolve()

            station[key] = str(resolved)

    output_dir = Path(experiment.get("output_dir", "results")).expanduser()
    if not output_dir.is_absolute():
        experiment["output_dir"] = str((config_dir.parent / output_dir).resolve())
    else:
        experiment["output_dir"] = str(output_dir.resolve())

    return config
