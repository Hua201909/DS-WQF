# -*- coding: utf-8 -*-
"""Aggregate per-run cost.json files into paper-ready computational-cost tables.

Reads every outputs_10seeds/<backbone>/{main,ablation}/<Station>/<model>/
seed_<s>/cost.json and writes:

  cost_summary_mean_std.csv
      backbone x station x variant, mean +/- std across seeds for
      train_seconds, inference_ms_per_sample, peak_gpu_memory_mb,
      plus trainable_parameters and mean epochs_run.

  cost_overhead_ratio.csv
      per backbone x station: DS-WQF (and each ablation variant) relative to
      the backbone baseline: train-time ratio, inference-time ratio,
      parameter ratio (1.0 by design -- DS-WQF does not change the
      architecture, so there is zero inference-time overhead).

Usage:
  python aggregate_costs.py [--root outputs_10seeds] [--out outputs_costs]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

BACKBONE_ORDER = ["lstm", "bilstm", "cnn", "timemixer", "itransformer"]
VARIANT_ORDER = [
    "baseline", "fgsm", "parameter_only", "fgsm_guided_parameter_only",
    "dual_space_clean_joint",
]


def variant_of(model_id: str, backbone: str) -> str:
    return "baseline" if model_id == backbone else model_id


def _sort_by_protocol(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    order = {b: i for i, b in enumerate(BACKBONE_ORDER)}
    vorder = {v: i for i, v in enumerate(VARIANT_ORDER)}
    frame = frame.copy()
    frame["_b"] = frame["backbone"].map(order).fillna(99)
    frame["_v"] = frame["variant"].map(vorder).fillna(99)
    return frame.sort_values(
        by=["_b", "station", "_v"]).drop(columns=["_b", "_v"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs_10seeds")
    parser.add_argument("--out", default="outputs_costs")
    args = parser.parse_args()

    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = []
    skipped = 0
    for path in sorted(root.rglob("cost.json")):
        parts = path.parts
        if "seed_" not in parts[-2]:
            continue
        # locate the "main"/"ablation" group component in the path
        group_idx = next(
            (i for i, p in enumerate(parts) if p in ("main", "ablation")), None
        )
        if group_idx is None or group_idx + 3 > len(parts) - 2:
            skipped += 1
            continue
        group = parts[group_idx]
        station, model_id = parts[group_idx + 1], parts[group_idx + 2]
        # backbone = the component right before the group, when it is a known
        # backbone name (new layout). Legacy layout (outputs_10seeds/main/...)
        # has no backbone component; infer it from the model id when possible.
        backbone = parts[group_idx - 1] if group_idx > 0 else None
        if backbone not in BACKBONE_ORDER:
            backbone = model_id if model_id in BACKBONE_ORDER else None
        if backbone is None:
            skipped += 1
            continue
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if variant_of(d.get("model", model_id), backbone) == "baseline" \
                and group == "ablation":
            continue  # ablation re-runs the baseline; keep the main-group copy
        d["backbone"], d["group"], d["variant"] = (
            backbone, group, variant_of(model_id, backbone))
        d["station"] = d.get("station", station)
        runs.append(d)
    if skipped:
        print(f"(skipped {skipped} cost.json files with unrecognised layout)")

    if not runs:
        raise SystemExit(f"No cost.json files found under {root}")

    df = pd.DataFrame(runs)
    metric_cols = [
        "train_seconds", "validation_seconds", "total_fit_seconds",
        "inference_ms_per_sample", "peak_gpu_memory_mb", "epochs_run",
    ]

    rows = []
    for (backbone, station, variant), g in df.groupby(
        ["backbone", "station", "variant"], sort=False
    ):
        row = {"backbone": backbone, "station": station, "variant": variant,
               "n_seeds": len(g)}
        for col in metric_cols:
            row[f"{col}_mean"] = g[col].astype(float).mean()
            row[f"{col}_std"] = g[col].astype(float).std(ddof=1) if len(g) > 1 else float("nan")
        row["trainable_parameters"] = int(g["trainable_parameters"].iloc[0])
        rows.append(row)
    summary = _sort_by_protocol(pd.DataFrame(rows))
    summary_path = out / "cost_summary_mean_std.csv"
    summary.to_csv(summary_path, index=False)

    # ---- overhead ratios vs the backbone baseline, per backbone x station ----
    ratio_rows = []
    for (backbone, station), g in summary.groupby(["backbone", "station"]):
        base = g[g["variant"] == "baseline"]
        if base.empty:
            continue
        b_fit = base["total_fit_seconds_mean"].iloc[0]
        b_inf = base["inference_ms_per_sample_mean"].iloc[0]
        b_par = base["trainable_parameters"].iloc[0]
        for _, r in g[g["variant"] != "baseline"].iterrows():
            ratio_rows.append({
                "backbone": backbone, "station": station,
                "variant": r["variant"],
                "train_time_ratio": r["total_fit_seconds_mean"] / b_fit if b_fit else float("nan"),
                "train_time_baseline_s": b_fit,
                "train_time_variant_s": r["total_fit_seconds_mean"],
                "inference_time_ratio": r["inference_ms_per_sample_mean"] / b_inf if b_inf else float("nan"),
                "inference_ms_baseline": b_inf,
                "inference_ms_variant": r["inference_ms_per_sample_mean"],
                "parameter_ratio": r["trainable_parameters"] / b_par if b_par else float("nan"),
            })
    ratios = _sort_by_protocol(pd.DataFrame(ratio_rows))
    ratio_path = out / "cost_overhead_ratio.csv"
    ratios.to_csv(ratio_path, index=False)

    print(f"Scanned {len(runs)} runs -> {summary_path}")
    print(f"                       -> {ratio_path}")
    dswqf = ratios[ratios["variant"] == "dual_space_clean_joint"] if not ratios.empty else ratios
    if not dswqf.empty:
        print("\nDS-WQF overhead vs baseline (mean across stations):")
        print(f"  train-time ratio : {dswqf['train_time_ratio'].mean():.2f}x")
        print(f"  inference ratio  : {dswqf['inference_time_ratio'].mean():.3f}x")
        print(f"  parameter ratio  : {dswqf['parameter_ratio'].mean():.4f}x")


if __name__ == "__main__":
    main()
