import numpy as np
import pandas as pd
import pytest

from dswqf.data import normalize_header, prepare_station


FEATURE_COLUMNS = [
    "\u6c34\u6e29\u2103",
    "pH\u503c\u65e0\u91cf\u7eb2",
    "\u6eb6\u89e3\u6c27mg/L",
    "\u7535\u5bfc\u7387\u03bcs/cm",
    "\u6d4a\u5ea6NTU",
]
TARGET_COLUMN = "\u6eb6\u89e3\u6c27mg/L"
ID_COLUMN = "\u5e8f\u53f7"


def _make_chinese_header_frame(row_count: int) -> pd.DataFrame:
    return pd.DataFrame({
        ID_COLUMN: np.arange(row_count),
        FEATURE_COLUMNS[0]: np.linspace(10.0, 20.0, row_count),
        FEATURE_COLUMNS[1]: np.linspace(6.5, 8.0, row_count),
        FEATURE_COLUMNS[2]: np.linspace(7.0, 10.0, row_count),
        FEATURE_COLUMNS[3]: np.linspace(100.0, 150.0, row_count),
        FEATURE_COLUMNS[4]: np.linspace(1.0, 5.0, row_count),
        "\u9ad8\u9530\u9178\u76d0\u6307\u6570mg/L": np.linspace(0.2, 2.0, row_count),
        "\u603b\u6c2emg/L": np.linspace(0.5, 2.5, row_count),
    })


def test_prepare_station_matches_chinese_headers_and_ignores_column_order(tmp_path):
    row_count = 40
    frame = _make_chinese_header_frame(row_count)
    train_path = tmp_path / "station_train.xlsx"
    test_path = tmp_path / "station_test.xlsx"
    frame.to_excel(train_path, index=False)

    # Reorder the test workbook to verify that matching is header-based.
    test_columns = [
        ID_COLUMN,
        FEATURE_COLUMNS[4],
        FEATURE_COLUMNS[3],
        FEATURE_COLUMNS[2],
        FEATURE_COLUMNS[0],
        FEATURE_COLUMNS[1],
        "\u603b\u6c2emg/L",
        "\u9ad8\u9530\u9178\u76d0\u6307\u6570mg/L",
    ]
    frame.iloc[:20][test_columns].to_excel(test_path, index=False)

    prepared = prepare_station(
        {
            "name": "TestStation",
            "train_file": str(train_path),
            "test_file": str(test_path),
        },
        {
            "feature_columns": FEATURE_COLUMNS,
            "target_column": TARGET_COLUMN,
            "id_column": ID_COLUMN,
            "time_column": None,
            "sequence_length": 4,
            "train_ratio": 0.8,
        },
    )

    assert len(prepared.feature_names) == 5
    assert prepared.train_loader_dataset[0][0].shape == (4, 5)
    assert prepared.n_train_targets == 28
    assert prepared.n_val_targets == 8
    assert prepared.n_test_targets == 16
    assert len(prepared.validation_metadata) == prepared.n_val_targets
    assert normalize_header(FEATURE_COLUMNS[0]) in prepared.validation_metadata.columns
    assert prepared.test_metadata.loc[0, "test_source_row"] == 6
    assert prepared.test_metadata.loc[0, "record_id"] == "4"
    assert np.isclose(prepared.test_metadata.loc[0, "actual"], frame.loc[4, TARGET_COLUMN])


def test_header_normalization_handles_full_width_and_whitespace():
    assert normalize_header(" \uff30\uff48 \u503c ") == normalize_header("Ph\u503c")


def test_missing_feature_header_raises_clear_error(tmp_path):
    frame = _make_chinese_header_frame(20).drop(columns=[FEATURE_COLUMNS[4]])
    path = tmp_path / "missing_feature.xlsx"
    frame.to_excel(path, index=False)

    with pytest.raises(ValueError, match="Missing required headers"):
        from dswqf.data import _read_workbook

        _read_workbook(
            path,
            FEATURE_COLUMNS,
            TARGET_COLUMN,
            id_column=ID_COLUMN,
        )
