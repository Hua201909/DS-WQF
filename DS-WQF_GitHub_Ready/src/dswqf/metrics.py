from __future__ import annotations

import numpy as np
import pandas as pd


# The final Holm family contains only these three ablation-vs-DS-WQF
# comparisons. The clean baseline remains in descriptive result tables but
# is deliberately excluded from the corrected significance-test family.
ABLATION_COMPARATORS = (
    "fgsm",
    "parameter_only",
    "fgsm_guided_parameter_only",
)
EXPECTED_PAIRED_SEEDS = 10


def calculate_metrics(predictions, actuals) -> dict[str, float]:
    pred = np.asarray(predictions, dtype=float).reshape(-1)
    true = np.asarray(actuals, dtype=float).reshape(-1)
    if pred.size == 0 or pred.size != true.size:
        raise ValueError("Predictions and targets must be non-empty and have the same length.")
    errors = pred - true
    abs_errors = np.abs(errors)
    smape = np.mean(
        2.0 * abs_errors / (np.abs(pred) + np.abs(true) + 1e-8)
    ) * 100.0
    return {
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "MAE": float(np.mean(abs_errors)),
        "SMAPE": float(smape),
    }


def summarize_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    metric_names = ["RMSE", "MAE", "SMAPE"]
    rows = []
    for (station, model), group in metrics_df.groupby(
        ["station", "model"], sort=False
    ):
        row = {
            "station": station,
            "model": model,
            "n_runs": int(group["seed"].nunique()),
        }
        for metric in metric_names:
            mean = float(group[metric].mean())
            std = float(group[metric].std(ddof=1)) if len(group) > 1 else np.nan
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_mean_plus_minus_std"] = (
                f"{mean:.6f} +/- {std:.6f}"
                if np.isfinite(std)
                else f"{mean:.6f} (single seed; SD not estimated)"
            )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_cost(cost_df: pd.DataFrame) -> pd.DataFrame:
    numeric = [
        "train_seconds",
        "validation_seconds",
        "total_fit_seconds",
        "test_seconds",
        "inference_ms_per_sample",
        "train_samples_per_second",
        "peak_gpu_memory_mb",
        "trainable_parameters",
        "epochs_run",
    ]
    rows = []
    for (station, model), group in cost_df.groupby(
        ["station", "model"], sort=False
    ):
        row = {
            "station": station,
            "model": model,
            "n_runs": int(group["seed"].nunique()),
        }
        for col in numeric:
            values = pd.to_numeric(group[col], errors="coerce").dropna()
            if values.empty:
                row[f"{col}_mean"] = np.nan
                row[f"{col}_std"] = np.nan
                row[f"{col}_mean_plus_minus_std"] = ""
            else:
                mean = float(values.mean())
                std = float(values.std(ddof=1)) if len(values) > 1 else np.nan
                row[f"{col}_mean"] = mean
                row[f"{col}_std"] = std
                row[f"{col}_mean_plus_minus_std"] = (
                    f"{mean:.4f} +/- {std:.4f}"
                    if np.isfinite(std)
                    else f"{mean:.4f} (single seed; SD not estimated)"
                )
        rows.append(row)
    return pd.DataFrame(rows)


def paired_seed_tests(
    metrics_df: pd.DataFrame,
    reference_model: str = "dual_space_clean_joint",
) -> pd.DataFrame:
    """Paired tests for the three retained ablations vs Full DS-WQF.

    Tests are paired by random seed, never by time point. The clean baseline
    is retained in descriptive summaries but excluded from this Holm family.
    The confidence interval is comparator minus reference; a positive
    difference means the reference model has a lower error.
    """
    try:
        from scipy.stats import t, ttest_rel, wilcoxon
    except Exception:
        return pd.DataFrame()

    rows = []
    metrics = ["RMSE", "MAE", "SMAPE"]
    for station in metrics_df["station"].drop_duplicates():
        station_df = metrics_df[metrics_df["station"] == station]
        for metric in metrics:
            pivot = station_df.pivot_table(
                index="seed", columns="model", values=metric, aggfunc="first"
            )
            if reference_model not in pivot.columns:
                continue
            present_comparators = [
                comparator for comparator in ABLATION_COMPARATORS
                if comparator in pivot.columns and comparator != reference_model
            ]
            if not present_comparators:
                # Main-only or ablation-only intermediate exports have no full
                # comparison family yet; the merged main+ablation export does.
                continue
            if len(present_comparators) != len(ABLATION_COMPARATORS):
                missing = sorted(set(ABLATION_COMPARATORS) - set(present_comparators))
                raise ValueError(
                    "Incomplete DS-WQF ablation comparison family; missing "
                    f"{missing} for station={station}, metric={metric}. "
                    "Holm correction requires all three retained comparisons."
                )
            for comparator in present_comparators:
                paired = pivot[[reference_model, comparator]].dropna()
                if len(paired) != EXPECTED_PAIRED_SEEDS:
                    raise ValueError(
                        f"Expected {EXPECTED_PAIRED_SEEDS} matched seeds for "
                        f"{station}/{metric}/{comparator}, found {len(paired)}. "
                        "Do not report significance tests from incomplete seed pairs."
                    )
                ref = paired[reference_model].to_numpy(dtype=float)
                comp = paired[comparator].to_numpy(dtype=float)
                diff = comp - ref
                n = int(len(diff))
                mean_diff = float(np.mean(diff))
                sd_diff = float(np.std(diff, ddof=1))
                se_diff = sd_diff / np.sqrt(n)
                if se_diff > 0:
                    critical = float(t.ppf(0.975, df=n - 1))
                    ci_low = mean_diff - critical * se_diff
                    ci_high = mean_diff + critical * se_diff
                else:
                    ci_low = mean_diff
                    ci_high = mean_diff
                if np.allclose(diff, 0):
                    t_p = 1.0
                    w_p = 1.0
                elif sd_diff <= 1e-14:
                    # A constant non-zero paired difference has a zero-width
                    # sample SD; avoid scipy's precision-loss warning.
                    t_p = 0.0
                    try:
                        w_p = float(wilcoxon(
                            diff, zero_method="wilcox", method="approx"
                        ).pvalue)
                    except Exception:
                        w_p = np.nan
                else:
                    t_p = float(ttest_rel(comp, ref, nan_policy="omit").pvalue)
                    try:
                        w_p = float(wilcoxon(
                            diff, zero_method="wilcox", method="approx"
                        ).pvalue)
                    except Exception:
                        w_p = np.nan
                rows.append({
                    "station": station,
                    "metric": metric,
                    "reference_model": reference_model,
                    "comparator": comparator,
                    "n_paired_seeds": n,
                    "mean_comparator_minus_reference": mean_diff,
                    "sd_paired_difference": sd_diff,
                    "difference_ci95_low": float(ci_low),
                    "difference_ci95_high": float(ci_high),
                    "paired_t_p": t_p,
                    "wilcoxon_p": w_p,
                })

    result = pd.DataFrame(rows)
    if result.empty:
        return result

    # Holm correction across exactly three ablation comparisons within each
    # station/metric family, separately for paired t-tests and Wilcoxon tests.
    for p_col in ("paired_t_p", "wilcoxon_p"):
        result[f"{p_col}_holm"] = np.nan
        for _, idx in result.groupby(["station", "metric"]).groups.items():
            pvals = result.loc[idx, p_col].to_numpy(dtype=float)
            valid = np.isfinite(pvals)
            if not valid.any():
                continue
            valid_idx = np.asarray(list(idx))[valid]
            order = np.argsort(pvals[valid])
            m = len(order)
            adjusted_sorted = np.maximum.accumulate(
                [(m - rank) * pvals[valid][order[rank]] for rank in range(m)]
            )
            adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
            adjusted = np.empty(m, dtype=float)
            adjusted[order] = adjusted_sorted
            result.loc[valid_idx, f"{p_col}_holm"] = adjusted
    return result
