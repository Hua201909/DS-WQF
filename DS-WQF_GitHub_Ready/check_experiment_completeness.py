from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from dswqf.config import load_config  # noqa: E402

BACKBONES = ["lstm", "bilstm", "cnn", "timemixer", "itransformer"]
MAIN_MODELS = ["{backbone}", "dual_space_clean_joint"]
ABLATION_MODELS = [
    "fgsm", "parameter_only", "fgsm_guided_parameter_only"
]
REQUIRED_RUN_FILES = [
    "best_model.pt", "metrics.json", "cost.json", "predictions.csv",
    "training_history.csv", "run_config.json",
]


def check_stage(
    output_root: Path,
    config_root: Path,
    backbones: list[str],
    stage: str,
    expected_seeds: int,
) -> list[str]:
    problems: list[str] = []
    for backbone in backbones:
        config_path = config_root / (
            "experiment.yaml" if backbone == "lstm"
            else f"experiment_{backbone}.yaml"
        )
        config = load_config(config_path)
        stations = config["stations"]
        seeds = [int(s) for s in config["training"]["seeds"]]
        if len(seeds) != expected_seeds:
            problems.append(
                f"{backbone}: config has {len(seeds)} seeds; expected {expected_seeds}."
            )
            continue

        groups: list[tuple[str, list[str]]] = []
        if stage in {"main", "all"}:
            groups.append(("main", [backbone, "dual_space_clean_joint"]))
        if stage in {"ablation", "all"}:
            groups.append(("ablation", ABLATION_MODELS))

        for group, models in groups:
            for station in stations:
                station_name = station["name"]
                for model_template in models:
                    model = model_template.format(backbone=backbone)
                    for seed in seeds:
                        run_dir = (
                            output_root / backbone / group / station_name / model
                            / f"seed_{seed}"
                        )
                        missing = [name for name in REQUIRED_RUN_FILES if not (run_dir / name).is_file()]
                        if missing:
                            problems.append(
                                f"{backbone}/{group}/{station_name}/{model}/seed_{seed}: "
                                f"missing {', '.join(missing)}"
                            )
                            continue
                        try:
                            with (run_dir / "metrics.json").open("r", encoding="utf-8") as f:
                                metric = json.load(f)
                            with (run_dir / "run_config.json").open("r", encoding="utf-8") as f:
                                run_cfg = json.load(f)
                            if int(metric.get("seed", -1)) != seed:
                                problems.append(f"{run_dir}: metrics seed does not match directory.")
                            if run_cfg.get("run_signature") is None:
                                problems.append(f"{run_dir}: missing run_signature; cannot verify resumed configuration.")
                            pred = pd.read_csv(run_dir / "predictions.csv")
                            if pred.empty:
                                problems.append(f"{run_dir}: predictions.csv is empty.")
                        except Exception as exc:
                            problems.append(f"{run_dir}: could not validate run artifacts ({exc}).")
    return problems


def check_robustness(
    robustness_csv: Path,
    backbones: list[str],
    config_root: Path,
    expected_seeds: int,
) -> list[str]:
    problems: list[str] = []
    if not robustness_csv.is_file():
        return [f"Missing robustness results: {robustness_csv}"]
    frame = pd.read_csv(robustness_csv)
    required_columns = {
        "checkpoint_sha256", "data_signature", "scenario_seed",
        "robustness_protocol_signature",
    }
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        return [
            "Robustness results lack current reproducibility fields: "
            + ", ".join(sorted(missing_columns))
        ]

    def scenario_key(name, level):
        return (str(name), None if pd.isna(level) else round(float(level), 12))

    required_scenarios = {
        ("clean", None),
        ("fgsm", 0.005), ("fgsm", 0.01), ("fgsm", 0.02), ("fgsm", 0.05),
        ("pgd", 0.01), ("pgd", 0.05),
        ("gaussian_noise", 0.01), ("gaussian_noise", 0.05), ("gaussian_noise", 0.10),
        ("missing_data", 0.05), ("missing_data", 0.10), ("missing_data", 0.20),
        ("parameter_injection", 0.005), ("parameter_injection", 0.01),
        ("parameter_injection", 0.02), ("parameter_injection", 0.05),
    }
    for backbone in backbones:
        cfg = load_config(config_root / ("experiment.yaml" if backbone == "lstm" else f"experiment_{backbone}.yaml"))
        configured_seeds = set(int(value) for value in cfg["training"]["seeds"])
        for station in cfg["stations"]:
            for model in [backbone, "dual_space_clean_joint"]:
                subset = frame[(frame["backbone"] == backbone) & (frame["station"] == station["name"]) & (frame["model"] == model)]
                found_seeds = sorted(pd.to_numeric(subset["seed"], errors="coerce").dropna().astype(int).unique())
                if len(found_seeds) != expected_seeds or set(found_seeds) != configured_seeds:
                    problems.append(
                        f"robustness {backbone}/{station['name']}/{model}: "
                        f"seeds={found_seeds}; expected={sorted(configured_seeds)}."
                    )
                for seed in found_seeds:
                    run = subset[subset["seed"] == seed]
                    if (
                        run["checkpoint_sha256"].nunique() != 1
                        or run["data_signature"].nunique() != 1
                        or run["robustness_protocol_signature"].nunique() != 1
                        or run["scenario_seed"].isna().any()
                    ):
                        problems.append(
                            f"robustness {backbone}/{station['name']}/{model}/seed_{seed}: "
                            "checkpoint/data fingerprints or scenario seeds are missing/inconsistent."
                        )
                    found = {
                        scenario_key(row.scenario, row.level)
                        for row in run.itertuples(index=False)
                    }
                    if found != required_scenarios or len(run) != len(required_scenarios):
                        problems.append(
                            f"robustness {backbone}/{station['name']}/{model}/seed_{seed}: "
                            f"scenario coverage incomplete ({len(found)}/{len(required_scenarios)})."
                        )
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate complete matched-seed DS-WQF experiments.")
    parser.add_argument("--root", default=str(ROOT / "outputs_10seeds"))
    parser.add_argument("--config-root", default=str(ROOT / "configs"))
    parser.add_argument("--backbones", nargs="+", default=BACKBONES, choices=BACKBONES)
    parser.add_argument("--stage", choices=["main", "ablation", "all", "robustness"], default="all")
    parser.add_argument("--expected-seeds", type=int, default=10)
    parser.add_argument("--robustness-csv", default=str(ROOT / "outputs_robustness" / "robustness_results.csv"))
    args = parser.parse_args()

    root = Path(args.root).resolve()
    config_root = Path(args.config_root).resolve()
    if args.stage == "robustness":
        problems = check_robustness(
            Path(args.robustness_csv).resolve(), args.backbones, config_root, args.expected_seeds
        )
    else:
        problems = check_stage(root, config_root, args.backbones, args.stage, args.expected_seeds)

    if problems:
        print(f"INCOMPLETE: {len(problems)} issue(s) found.")
        for problem in problems[:200]:
            print(f" - {problem}")
        if len(problems) > 200:
            print(f" ... {len(problems) - 200} additional issue(s) omitted.")
        raise SystemExit(1)
    print(f"COMPLETE: {args.stage} stage has {args.expected_seeds} matched seeds for all selected backbones/stations.")


if __name__ == "__main__":
    main()
