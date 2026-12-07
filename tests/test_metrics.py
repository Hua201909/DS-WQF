import numpy as np
import pandas as pd

from dswqf.metrics import paired_seed_tests


def test_holm_family_contains_only_three_ablation_comparisons():
    rows = []
    seeds = [1234, 42, 2024, 3407, 2025, 7, 21, 100, 2023, 2026]
    models = [
        "lstm",  # clean baseline: descriptive only, excluded from Holm family
        "dual_space_clean_joint",
        "fgsm",
        "parameter_only",
        "fgsm_guided_parameter_only",
    ]
    for seed_index, seed in enumerate(seeds):
        base = 1.0 + 0.03 * seed_index
        values = {
            "lstm": base * 1.20,
            "dual_space_clean_joint": base,
            "fgsm": base * 1.15,
            "parameter_only": base * 1.10,
            "fgsm_guided_parameter_only": base * 1.05,
        }
        for model, value in values.items():
            rows.append({
                "station": "GuanYan",
                "seed": seed,
                "model": model,
                "RMSE": value,
                "MAE": value * 0.8,
                "SMAPE": value * 2.0,
            })

    result = paired_seed_tests(pd.DataFrame(rows))
    expected = {
        "fgsm",
        "parameter_only",
        "fgsm_guided_parameter_only",
    }
    assert set(result["comparator"]) == expected
    assert len(result) == 3 * 3  # three comparisons x three metrics
    assert "lstm" not in set(result["comparator"])

    for _, family in result.groupby(["station", "metric"]):
        raw = family["paired_t_p"].to_numpy(dtype=float)
        adjusted = family["paired_t_p_holm"].to_numpy(dtype=float)
        order = np.argsort(raw)
        expected_sorted = np.minimum(
            1.0,
            np.maximum.accumulate(
                [(3 - rank) * raw[order[rank]] for rank in range(3)]
            ),
        )
        expected_adjusted = np.empty(3, dtype=float)
        expected_adjusted[order] = expected_sorted
        assert np.allclose(adjusted, expected_adjusted)


def test_incomplete_holm_family_is_rejected():
    rows = []
    for seed, base in zip(range(10), np.linspace(1.0, 1.9, 10)):
        for model, value in {
            "dual_space_clean_joint": base,
            "fgsm": base * 1.1,
            "parameter_only": base * 1.05,
            # fgsm_guided_parameter_only intentionally missing
        }.items():
            rows.append({
                "station": "GuanYan",
                "seed": seed,
                "model": model,
                "RMSE": value,
                "MAE": value * 0.8,
                "SMAPE": value * 2.0,
            })

    import pytest

    with pytest.raises(ValueError, match="Incomplete DS-WQF ablation comparison family"):
        paired_seed_tests(pd.DataFrame(rows))


def test_incomplete_seed_pairs_are_rejected():
    rows = []
    for seed, base in zip(range(9), np.linspace(1.0, 1.8, 9)):
        values = {
            "dual_space_clean_joint": base,
            "fgsm": base * 1.1,
            "parameter_only": base * 1.05,
            "fgsm_guided_parameter_only": base * 1.02,
        }
        for model, value in values.items():
            rows.append({
                "station": "GuanYan",
                "seed": seed,
                "model": model,
                "RMSE": value,
                "MAE": value * 0.8,
                "SMAPE": value * 2.0,
            })

    import pytest

    with pytest.raises(ValueError, match="Expected 10 matched seeds"):
        paired_seed_tests(pd.DataFrame(rows))
