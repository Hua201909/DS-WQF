from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


def normalize_header(value: Any) -> str:
    """Normalize an Excel header for robust name-based matching."""
    normalized = unicodedata.normalize("NFKC", str(value))
    return "".join(normalized.split())


@dataclass
class PreparedStation:
    station_name: str
    train_loader_dataset: Dataset
    val_loader_dataset: Dataset
    test_loader_dataset: Dataset
    feature_scaler: StandardScaler
    label_mean: float
    label_std: float
    test_metadata: pd.DataFrame
    validation_metadata: pd.DataFrame
    feature_names: list[str]
    target_name: str
    n_train_rows: int
    n_train_targets: int
    n_val_targets: int
    n_test_targets: int


class DOWindowDataset(Dataset):
    """Create sequence-to-one samples from chronological feature arrays."""

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        sequence_length: int,
        target_start: int,
        target_end: int,
    ) -> None:
        self.features = np.asarray(features, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.sequence_length = int(sequence_length)
        self.target_start = int(target_start)
        self.target_end = int(target_end)

        if self.target_start < self.sequence_length:
            raise ValueError("target_start must be at least sequence_length.")
        if self.target_end > len(self.features):
            raise ValueError("target_end exceeds the number of available rows.")
        if self.target_end <= self.target_start:
            raise ValueError("The selected data split contains no target samples.")

    def __len__(self) -> int:
        return self.target_end - self.target_start

    def __getitem__(self, index: int):
        target_index = self.target_start + index
        start_index = target_index - self.sequence_length
        x = self.features[start_index:target_index]
        y = self.labels[target_index]
        return torch.from_numpy(x.copy()), torch.tensor(y, dtype=torch.float32)


def _build_column_lookup(raw: pd.DataFrame, path: Path) -> dict[str, Any]:
    """Map normalized header names to the original workbook column labels."""
    lookup: dict[str, Any] = {}
    duplicates: list[str] = []

    for original_name in raw.columns:
        normalized_name = normalize_header(original_name)
        if normalized_name in lookup:
            duplicates.append(normalized_name)
        else:
            lookup[normalized_name] = original_name

    if duplicates:
        duplicate_names = sorted(set(duplicates))
        raise ValueError(
            f"Duplicate Excel headers after normalization in {path}: {duplicate_names}"
        )
    return lookup


def _read_workbook(
    file_path: str | Path,
    feature_columns: list[str],
    target_column: str,
    id_column: str | None = None,
    time_column: str | None = None,
) -> pd.DataFrame:
    """Read workbook fields by normalized header names, not column positions."""
    path = Path(file_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Workbook not found: {path}")

    raw = pd.read_excel(path, header=0)
    column_lookup = _build_column_lookup(raw, path)

    normalized_features = [normalize_header(name) for name in feature_columns]
    normalized_target = normalize_header(target_column)
    normalized_id = normalize_header(id_column) if id_column is not None else None
    normalized_time = normalize_header(time_column) if time_column is not None else None

    if not normalized_features:
        raise ValueError("At least one feature column must be configured.")
    if any(not name for name in normalized_features):
        raise ValueError("Feature column names cannot be empty.")
    if len(normalized_features) != len(set(normalized_features)):
        raise ValueError("Feature column names must be unique after normalization.")

    required_columns = list(dict.fromkeys(normalized_features + [normalized_target]))
    if normalized_id is not None:
        required_columns.append(normalized_id)
    if normalized_time is not None:
        required_columns.append(normalized_time)

    missing_columns = [name for name in required_columns if name not in column_lookup]
    if missing_columns:
        available = list(column_lookup.keys())
        raise ValueError(
            f"Missing required headers in {path}: {missing_columns}. "
            f"Available normalized headers: {available}"
        )

    data = pd.DataFrame(index=raw.index)
    for feature_name in normalized_features:
        source_name = column_lookup[feature_name]
        data[feature_name] = pd.to_numeric(raw[source_name], errors="coerce")

    target_source_name = column_lookup[normalized_target]
    data["target"] = pd.to_numeric(raw[target_source_name], errors="coerce")
    data["_source_row"] = np.arange(2, len(raw) + 2, dtype=int)

    if normalized_id is None:
        data["_record_id"] = ""
    else:
        id_source_name = column_lookup[normalized_id]
        data["_record_id"] = raw[id_source_name].astype("string").fillna("")

    if normalized_time is None:
        data["_timestamp"] = ""
    else:
        time_source_name = column_lookup[normalized_time]
        data["_timestamp"] = raw[time_source_name].astype("string").fillna("")

    numeric_columns = list(dict.fromkeys(normalized_features + ["target"]))
    data = data.dropna(subset=numeric_columns).reset_index(drop=True)
    if len(data) < 2:
        raise ValueError(
            f"Workbook has fewer than two valid rows after cleaning: {path}"
        )
    return data


def prepare_station(
    station_cfg: dict[str, Any],
    data_cfg: dict[str, Any],
) -> PreparedStation:
    """Prepare one station using configured Excel header names."""
    feature_columns = [normalize_header(name) for name in data_cfg["feature_columns"]]
    target_column = normalize_header(data_cfg["target_column"])
    id_column = data_cfg.get("id_column")
    time_column = data_cfg.get("time_column")
    sequence_length = int(data_cfg.get("sequence_length", 64))
    train_ratio = float(data_cfg.get("train_ratio", 0.8))

    train_df = _read_workbook(
        station_cfg["train_file"],
        feature_columns,
        target_column,
        id_column=id_column,
        time_column=time_column,
    )
    test_df = _read_workbook(
        station_cfg["test_file"],
        feature_columns,
        target_column,
        id_column=id_column,
        time_column=time_column,
    )

    total_train_rows = len(train_df)
    train_end = int(total_train_rows * train_ratio)
    if train_end <= sequence_length:
        raise ValueError(
            f"Station {station_cfg['name']} has too few training rows for "
            f"a sequence length of {sequence_length}."
        )
    if train_end >= total_train_rows:
        raise ValueError(f"Station {station_cfg['name']} has an empty validation split.")
    if len(test_df) <= sequence_length:
        raise ValueError(
            f"Station {station_cfg['name']} test workbook must contain more than "
            f"{sequence_length} valid rows. The first sequence_length rows are used "
            "as test-history context and are not scored as targets."
        )

    feature_scaler = StandardScaler()
    feature_scaler.fit(
        train_df.loc[:train_end - 1, feature_columns].to_numpy(dtype=np.float32)
    )
    train_x = feature_scaler.transform(
        train_df[feature_columns].to_numpy(dtype=np.float32)
    ).astype(np.float32)
    test_x = feature_scaler.transform(
        test_df[feature_columns].to_numpy(dtype=np.float32)
    ).astype(np.float32)

    train_y_raw = train_df["target"].to_numpy(dtype=np.float32)
    label_mean = float(train_y_raw[:train_end].mean())
    label_std = float(train_y_raw[:train_end].std())
    if not np.isfinite(label_std) or label_std < 1e-12:
        label_std = 1.0

    train_y = ((train_y_raw - label_mean) / label_std).astype(np.float32)
    test_y_raw = test_df["target"].to_numpy(dtype=np.float32)
    test_y = ((test_y_raw - label_mean) / label_std).astype(np.float32)

    train_dataset = DOWindowDataset(
        train_x,
        train_y,
        sequence_length,
        target_start=sequence_length,
        target_end=train_end,
    )
    val_dataset = DOWindowDataset(
        train_x,
        train_y,
        sequence_length,
        target_start=train_end,
        target_end=total_train_rows,
    )
    test_dataset = DOWindowDataset(
        test_x,
        test_y,
        sequence_length,
        target_start=sequence_length,
        target_end=len(test_df),
    )

    target_rows = test_df.iloc[sequence_length:].copy()
    timestamps = (
        target_rows["_timestamp"].tolist()
        if time_column is not None
        else [None] * len(target_rows)
    )
    record_ids = (
        target_rows["_record_id"].tolist()
        if id_column is not None
        else [None] * len(target_rows)
    )

    test_metadata = pd.DataFrame({
        "record_id": record_ids,
        "timestamp": timestamps,
        "test_source_row": target_rows["_source_row"].to_numpy(dtype=int),
        "actual": target_rows["target"].to_numpy(dtype=float),
    })

    validation_rows = train_df.iloc[train_end:].copy()
    validation_timestamps = (
        validation_rows["_timestamp"].tolist()
        if time_column is not None
        else [None] * len(validation_rows)
    )
    validation_record_ids = (
        validation_rows["_record_id"].tolist()
        if id_column is not None
        else [None] * len(validation_rows)
    )
    validation_metadata = pd.DataFrame({
        "record_id": validation_record_ids,
        "timestamp": validation_timestamps,
        "validation_source_row": validation_rows["_source_row"].to_numpy(dtype=int),
        **{
            feature_name: validation_rows[feature_name].to_numpy(dtype=float)
            for feature_name in feature_columns
        },
        "actual": validation_rows["target"].to_numpy(dtype=float),
    })

    return PreparedStation(
        station_name=str(station_cfg["name"]),
        train_loader_dataset=train_dataset,
        val_loader_dataset=val_dataset,
        test_loader_dataset=test_dataset,
        feature_scaler=feature_scaler,
        label_mean=label_mean,
        label_std=label_std,
        test_metadata=test_metadata,
        validation_metadata=validation_metadata,
        feature_names=feature_columns,
        target_name=target_column,
        n_train_rows=total_train_rows,
        n_train_targets=len(train_dataset),
        n_val_targets=len(val_dataset),
        n_test_targets=len(test_dataset),
    )


def make_loaders(
    prepared: PreparedStation,
    batch_size: int,
    num_workers: int,
    seed: int,
    device: torch.device,
):
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    common = {
        "batch_size": int(batch_size),
        "num_workers": int(num_workers),
        "pin_memory": device.type == "cuda",
        "persistent_workers": int(num_workers) > 0,
        "drop_last": False,
    }
    train_loader = DataLoader(
        prepared.train_loader_dataset,
        shuffle=True,
        generator=generator,
        **common,
    )
    val_loader = DataLoader(
        prepared.val_loader_dataset,
        shuffle=False,
        **common,
    )
    test_loader = DataLoader(
        prepared.test_loader_dataset,
        shuffle=False,
        **common,
    )
    return train_loader, val_loader, test_loader
