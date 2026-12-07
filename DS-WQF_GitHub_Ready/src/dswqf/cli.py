from __future__ import annotations

import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

from .config import load_config
from .engine import run_experiments


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run reproducible multi-station DS-WQF water-quality forecasting experiments."
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "experiment.yaml"),
        help="YAML experiment configuration.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override experiment.output_dir.",
    )
    parser.add_argument(
        "--backbone",
        default=None,
        choices=["lstm", "bilstm", "cnn", "timemixer", "itransformer"],
        help="Override experiment.models with [backbone, dual_space_clean_joint] "
             "for the main clean-vs-DS-WQF comparison.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Override training.seeds from the config (e.g. --seeds 1234 42).",
    )
    parser.add_argument(
        "--tune-only",
        action="store_true",
        help="Run validation grid search only; do not evaluate on the test set.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse complete runs only when their saved configuration fingerprint matches.",
    )
    args = parser.parse_args()

    config_path = Path(args.config).expanduser()
    if not config_path.is_absolute():
        # Resolve relative config paths against this project, not the caller's
        # current working directory. This prevents accidentally loading a stale
        # config from the parent directory.
        config_path = PROJECT_ROOT / config_path
    config = load_config(config_path)
    if args.backbone:
        config["experiment"]["models"] = [args.backbone, "dual_space_clean_joint"]
    if args.seeds:
        config["training"]["seeds"] = list(dict.fromkeys(args.seeds))
    if args.output_dir:
        config["experiment"]["output_dir"] = args.output_dir
    run_experiments(config, tune_only=args.tune_only, resume=args.resume)


if __name__ == "__main__":
    main()
