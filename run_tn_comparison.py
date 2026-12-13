# -*- coding: utf-8 -*-
"""Run baseline vs DS-WQF comparison for all backbones on five stations.

This script actually RUNS the experiment program (training + evaluation),
then aggregates metrics and plots comparison figures.

Protocol (mirrors the paper):
  - 4 backbones: lstm / bilstm / cnn / itransformer
  - 2 models each: <backbone> (baseline) and dual_space_clean_joint (DS-WQF)
  - 5 stations: GuanYan / HuangShaWan / BaiShaZhou / DaRongJiang (config
    4stations.yaml) + FuXing (config experiment_fuxing.yaml, eps=0.01,
    lambda_s=0.2 station-specific protocol)
  - paired seeds (default: the full 10-seed list in the configs)

Outputs (folder jizhunduibi_TN/):
  runs/<backbone>/{main,fuxing}/...   raw experiment outputs
  fit_<station>.png/.pdf              observed vs baseline vs DS-WQF curves
  metric_<rmse|mae|smape>.png/.pdf    grouped bar charts per station
  metrics_comparison.csv              mean+-std metrics + improvement %
  metrics_by_seed_all.csv             per-seed raw metrics
  run_log.txt                         full console log of the runs

Usage:
  python run_tn_comparison.py                       # full 10-seed protocol
  python run_tn_comparison.py --seeds 1234          # quick single-seed run
  python run_tn_comparison.py --backbones lstm cnn  # subset of backbones
  python run_tn_comparison.py --skip-train          # re-aggregate existing runs
  python run_tn_comparison.py --resume              # reuse completed runs
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent
BACKBONES = ["lstm", "bilstm", "cnn", "itransformer"]
BACKBONE_TITLES = {
    "lstm": "LSTM",
    "bilstm": "BiLSTM",
    "cnn": "CNN",
    "itransformer": "iTransformer",
}
STATION_ORDER = ["GuanYan", "HuangShaWan", "BaiShaZhou", "DaRongJiang", "FuXing"]
DSWQF_ID = "dual_space_clean_joint"
METRICS = ["RMSE", "MAE", "SMAPE"]
CONFIGS = {
    "main": "configs/TN/4stations.yaml",        # 4 stations, eps=0.05, lambda_s=0.1
    "fuxing": "configs/TN/experiment_fuxing.yaml",  # FuXing only, eps=0.01, lambda_s=0.2
}
STATIONS_IN_GROUP = {
    "main": STATION_ORDER[:4],
    "fuxing": ["FuXing"],
}


def run_one(backbone: str, group: str, seeds, out_root: Path, resume: bool,
            log_fh) -> float:
    """Run run_experiments.py for one backbone + config group. Returns minutes."""
    output_dir = out_root / backbone / group
    cmd = [sys.executable, str(PROJECT_ROOT / "run_experiments.py"),
           "--config", CONFIGS[group],
           "--backbone", backbone,
           "--output-dir", str(output_dir)]
    if seeds:
        cmd += ["--seeds"] + [str(s) for s in seeds]
    if resume:
        cmd += ["--resume"]
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    log_fh.write(f"\n>>> {' '.join(cmd)}\n")
    log_fh.flush()
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    minutes = (time.perf_counter() - t0) / 60.0
    if proc.returncode != 0:
        raise RuntimeError(
            f"run_experiments.py failed for backbone={backbone} group={group} "
            f"(exit code {proc.returncode}). See jizhunduibi_TN/run_log.txt")
    return minutes


def collect_metrics(out_root: Path, backbones) -> pd.DataFrame:
    frames = []
    for bb in backbones:
        for group in CONFIGS:
            p = out_root / bb / group / "tables" / "metrics_by_seed.csv"
            if not p.is_file():
                print(f"[warn] missing {p}")
                continue
            df = pd.read_csv(p)
            df.insert(0, "backbone", bb)
            frames.append(df)
    if not frames:
        raise RuntimeError("No metrics_by_seed.csv found - did training run?")
    return pd.concat(frames, ignore_index=True)


def collect_predictions(out_root: Path, backbones) -> pd.DataFrame:
    """Mean-across-seeds predictions per (backbone, station, model, row)."""
    frames = []
    for bb in backbones:
        for group in CONFIGS:
            p = out_root / bb / group / "predictions_actual_vs_predicted.csv"
            if not p.is_file():
                print(f"[warn] missing {p}")
                continue
            df = pd.read_csv(p, usecols=lambda c: c in
                             ("station", "model", "seed", "test_source_row", "actual", "prediction"))
            df.insert(0, "backbone", bb)
            frames.append(df)
    if not frames:
        raise RuntimeError("No prediction CSV found - did training run?")
    all_df = pd.concat(frames, ignore_index=True)
    mean_df = (all_df.groupby(["backbone", "station", "model", "test_source_row"],
                              sort=False)
               .agg(actual=("actual", "first"),
                    prediction=("prediction", "mean"),
                    n_seeds=("seed", "nunique"))
               .reset_index())
    return mean_df


def summarize(metrics_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (bb, station, model), part in metrics_df.groupby(
            ["backbone", "station", "model"], sort=False):
        row = {"backbone": bb, "station": station, "model": model,
               "n_seeds": int(part["seed"].nunique())}
        for m in METRICS:
            vals = pd.to_numeric(part[m], errors="coerce").dropna()
            row[f"{m}_mean"] = float(vals.mean()) if len(vals) else np.nan
            row[f"{m}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
        rows.append(row)
    summary = pd.DataFrame(rows)
    # improvement of DS-WQF over baseline
    summary["role"] = np.where(summary["model"] == DSWQF_ID, "DS-WQF", "baseline")
    pivot = summary.pivot_table(index=["backbone", "station"], columns="role",
                                values=[f"{m}_mean" for m in METRICS])
    for m in METRICS:
        base = pivot[(f"{m}_mean", "baseline")]
        dswqf = pivot[(f"{m}_mean", "DS-WQF")]
        summary[f"{m}_improvement_pct"] = summary.apply(
            lambda r: (base.loc[(r["backbone"], r["station"])]
                       - dswqf.loc[(r["backbone"], r["station"])])
            / base.loc[(r["backbone"], r["station"])] * 100.0
            if r["role"] == "DS-WQF" else np.nan, axis=1)
    # order columns nicely
    cols = ["backbone", "station", "model", "role", "n_seeds"]
    for m in METRICS:
        cols += [f"{m}_mean", f"{m}_std", f"{m}_improvement_pct"]
    return summary[cols]


def plot_fit_curves(mean_pred: pd.DataFrame, out_dir: Path, n_points: int, dpi: int):
    for station in STATION_ORDER:
        sub = mean_pred[mean_pred["station"] == station]
        if sub.empty:
            print(f"[warn] no prediction data for {station}")
            continue
        backbones = [b for b in BACKBONES if (sub["backbone"] == b).any()]
        if not backbones:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
        axes = axes.ravel()
        for ax in axes[len(backbones):]:
            ax.set_visible(False)
        for ax, bb in zip(axes, backbones):
            sbb = sub[sub["backbone"] == bb]
            obs = sbb[sbb["model"] != DSWQF_ID].sort_values("test_source_row")
            ds = sbb[sbb["model"] == DSWQF_ID].sort_values("test_source_row")
            if obs.empty or ds.empty:
                continue
            x = np.arange(min(n_points, len(obs)))
            ax.plot(x, obs["actual"].to_numpy()[:len(x)], "k--", lw=1.2,
                    label="Observed TN")
            ax.plot(x, obs["prediction"].to_numpy()[:len(x)], color="#1f6fb2",
                    lw=1.4, alpha=0.85, label="Baseline")
            ax.plot(x, ds["prediction"].to_numpy()[:len(x)], color="#e8853d",
                    lw=1.4, label="DS-WQF")
            ax.set_title(f"{BACKBONE_TITLES.get(bb, bb)}", fontsize=11)
            ax.set_ylabel("TN (mg/L)", fontsize=10)
            ax.grid(alpha=0.3)
        axes[-1].set_xlabel("Hourly test point index", fontsize=10)
        axes[-2].set_xlabel("Hourly test point index", fontsize=10)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
                   fontsize=10)
        fig.suptitle(f"Observed vs predicted TN - {station}", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"fit_{station.lower()}.{ext}", dpi=dpi)
        plt.close(fig)
        print(f"[plot] fit_{station.lower()}.png/.pdf")


def plot_metric_bars(summary: pd.DataFrame, out_dir: Path, dpi: int):
    for metric in METRICS:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7))
        axes = axes.ravel()
        for ax, bb in zip(axes, BACKBONES):
            sbb = summary[(summary["backbone"] == bb)
                          & (summary["station"].isin(STATION_ORDER))]
            if sbb.empty:
                ax.set_visible(False)
                continue
            piv = sbb.pivot_table(index="station", columns="role",
                                  values=f"{metric}_mean")
            piv = piv.reindex([s for s in STATION_ORDER if s in piv.index])
            x = np.arange(len(piv))
            w = 0.38
            ax.bar(x - w / 2, piv["baseline"], w, color="#9aa5b1",
                   label="Baseline")
            ax.bar(x + w / 2, piv["DS-WQF"], w, color="#2f6db5", label="DS-WQF")
            ax.set_xticks(x)
            ax.set_xticklabels(piv.index, rotation=20, fontsize=9)
            ax.set_title(BACKBONE_TITLES.get(bb, bb), fontsize=11)
            ax.set_ylabel(f"{metric} ({'%' if metric == 'SMAPE' else 'mg/L'})",
                          fontsize=10)
            ax.grid(axis="y", alpha=0.3)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
        fig.suptitle(f"Baseline vs DS-WQF - {metric} (mean over seeds)", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"metric_{metric.lower()}.{ext}", dpi=dpi)
        plt.close(fig)
        print(f"[plot] metric_{metric.lower()}.png/.pdf")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="Paired seeds (default: full 10-seed list from configs)")
    ap.add_argument("--backbones", nargs="+", default=BACKBONES,
                    choices=BACKBONES, help="Backbones to run")
    ap.add_argument("--out-dir", default="jizhunduibi_TN",
                    help="Output folder (default: jizhunduibi_TN)")
    ap.add_argument("--n", type=int, default=300,
                    help="Test points shown in fit curves (default 300)")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--resume", action="store_true",
                    help="Pass --resume to run_experiments.py (reuse complete runs)")
    ap.add_argument("--skip-train", action="store_true",
                    help="Skip training; only aggregate + plot existing runs")
    args = ap.parse_args()

    out_dir = (PROJECT_ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_root = out_dir / "runs"

    log_fh = (out_dir / "run_log.txt").open("a", encoding="utf-8")
    t_start = time.perf_counter()

    if not args.skip_train:
        for bb in args.backbones:
            for group in CONFIGS:
                mins = run_one(bb, group, args.seeds, out_root, args.resume, log_fh)
                print(f"[done] {bb}/{group} in {mins:.1f} min")
                log_fh.write(f"[done] {bb}/{group} in {mins:.1f} min\n")

    metrics_df = collect_metrics(out_root, args.backbones)
    metrics_df.to_csv(out_dir / "metrics_by_seed_all.csv",
                      index=False, encoding="utf-8-sig")
    summary = summarize(metrics_df)
    summary.to_csv(out_dir / "metrics_comparison.csv",
                   index=False, encoding="utf-8-sig")
    print(f"[table] metrics_comparison.csv "
          f"({len(summary)} rows = {len(args.backbones)} backbones x 5 stations x 2 roles)")

    mean_pred = collect_predictions(out_root, args.backbones)
    mean_pred.to_csv(out_dir / "predictions_mean_across_seeds_all.csv",
                     index=False, encoding="utf-8-sig")
    plot_fit_curves(mean_pred, out_dir, args.n, args.dpi)
    plot_metric_bars(summary, out_dir, args.dpi)

    total = (time.perf_counter() - t_start) / 60.0
    print(f"\nAll done in {total:.1f} min. Outputs in: {out_dir}")
    log_fh.write(f"\nAll done in {total:.1f} min. Outputs in: {out_dir}\n")
    log_fh.close()

    # console summary of improvements
    print("\n=== DS-WQF improvement over baseline (RMSE mean over seeds) ===")
    piv = summary.pivot_table(index="backbone", columns="station",
                              values="RMSE_improvement_pct")
    piv = piv.reindex(columns=[s for s in STATION_ORDER if s in piv.columns])
    print(piv.to_string(float_format=lambda v: f"{v:+.2f}%"))


if __name__ == "__main__":
    main()
