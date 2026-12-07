from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dswqf.config import load_config
from dswqf.engine import run_experiments


# The clean baseline and full DS-WQF results are produced by the main runs.
# This script runs only the additional ablation objectives, avoiding duplicate
# baseline/full-method training while preserving matched seeds.
ABLATION_VARIANTS = [
    "fgsm",
    "parameter_only",
    "fgsm_guided_parameter_only",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run matched-seed DS-WQF ablation experiments for one backbone."
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "experiment.yaml"),
        help="YAML experiment configuration.",
    )
    parser.add_argument(
        "--backbone",
        default="lstm",
        choices=["lstm", "bilstm", "cnn", "timemixer", "itransformer"],
        help="Backbone used by all ablation objectives.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "outputs_10seeds" / "ablation"),
        help="Directory for ablation outputs.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Override the seed list from the config.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume only complete runs with matching configuration fingerprints.",
    )
    parser.add_argument(
        "--tune-only",
        action="store_true",
        help="Run validation-only tuning before final ablation evaluation.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    config["experiment"]["backbone"] = args.backbone
    config["experiment"]["models"] = list(ABLATION_VARIANTS)
    config["experiment"]["reference_model"] = "dual_space_clean_joint"
    config["experiment"]["output_dir"] = str(Path(args.output_dir).resolve())
    if args.seeds:
        config["training"]["seeds"] = list(dict.fromkeys(args.seeds))

    run_experiments(config, tune_only=args.tune_only, resume=args.resume)


if __name__ == "__main__":
    main()
