"""Matched-seed robustness evaluation for all DS-WQF backbones.

The same corruption realization is reused for a given (station, seed, scenario)
across the baseline and DS-WQF checkpoints. FGSM/PGD remain model-adaptive
attacks: each model receives an attack generated from its own input gradient,
with identical attack radii and iteration settings.

Scenarios: clean, FGSM, PGD, Gaussian input noise, random missing-input
masking, and controlled parameter injection. All metrics are computed in the
original target units. Results are saved incrementally so interrupted runs can
be resumed.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dswqf.config import load_config  # noqa: E402
from dswqf.data import make_loaders, prepare_station  # noqa: E402
from dswqf.engine import _build_backbone, seed_everything, select_device  # noqa: E402
from dswqf.metrics import calculate_metrics  # noqa: E402

FGSM_RADII = [0.005, 0.01, 0.02, 0.05]
PGD_RADII = [0.01, 0.05]
PGD_STEPS = 10
NOISE_SIGMAS = [0.01, 0.05, 0.10]
MISSING_RATES = [0.05, 0.10, 0.20]
PARAM_REL_NOISE = [0.005, 0.01, 0.02, 0.05]
ROBUSTNESS_PROTOCOL_VERSION = "dswqf-robustness-v2"
SCENARIOS: list[tuple[str, float | None]] = (
    [("clean", None)]
    + [("fgsm", value) for value in FGSM_RADII]
    + [("pgd", value) for value in PGD_RADII]
    + [("gaussian_noise", value) for value in NOISE_SIGMAS]
    + [("missing_data", value) for value in MISSING_RATES]
    + [("parameter_injection", value) for value in PARAM_REL_NOISE]
)
ROBUSTNESS_PROTOCOL_SIGNATURE = hashlib.sha256(
    json.dumps({
        "version": ROBUSTNESS_PROTOCOL_VERSION,
        "scenarios": SCENARIOS,
        "pgd_steps": PGD_STEPS,
    }, sort_keys=True).encode("utf-8")
).hexdigest()


@contextlib.contextmanager
def _cudnn_disabled():
    """Allow recurrent-network input-gradient calculation in evaluation mode."""
    backend = torch.backends.cudnn
    was_enabled = backend.enabled
    backend.enabled = False
    try:
        yield
    finally:
        backend.enabled = was_enabled


def _stable_seed(*parts: Any) -> int:
    payload = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _cpu_generator(seed: int) -> torch.Generator:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    return generator


def _fgsm_perturb(radius: float) -> Callable:
    def perturb(model: torch.nn.Module, inputs: torch.Tensor, targets: torch.Tensor):
        with _cudnn_disabled():
            x = inputs.detach().clone().requires_grad_(True)
            model.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(x).squeeze(-1), targets)
            gradient = torch.autograd.grad(loss, x, retain_graph=False)[0]
        return (inputs + float(radius) * gradient.sign()).detach()
    return perturb


def _pgd_perturb(
    radius: float, steps: int, generator: torch.Generator
) -> Callable:
    alpha = float(radius) / 4.0

    def perturb(model: torch.nn.Module, inputs: torch.Tensor, targets: torch.Tensor):
        # CPU-generated random starts make the corruption seed independent of
        # the CUDA generator implementation and reproducible across checkpoints.
        random_start = torch.rand(
            inputs.shape, generator=generator, dtype=torch.float32
        ).to(inputs.device)
        x0 = inputs.detach()
        adv = (x0 + (2.0 * random_start - 1.0) * float(radius)).detach()
        for _ in range(int(steps)):
            with _cudnn_disabled():
                adv = adv.detach().requires_grad_(True)
                model.zero_grad(set_to_none=True)
                loss = F.mse_loss(model(adv).squeeze(-1), targets)
                gradient = torch.autograd.grad(loss, adv, retain_graph=False)[0]
            with torch.no_grad():
                adv = adv + alpha * gradient.sign()
                adv = torch.maximum(torch.minimum(adv, x0 + radius), x0 - radius)
                adv = torch.clamp(adv, -8.0, 8.0)
        return adv.detach()
    return perturb


def _noise_perturb(sigma: float, generator: torch.Generator) -> Callable:
    def perturb(model: torch.nn.Module, inputs: torch.Tensor, targets: torch.Tensor):
        noise = torch.randn(
            inputs.shape, generator=generator, dtype=torch.float32
        ).to(inputs.device)
        return (inputs + float(sigma) * noise).detach()
    return perturb


def _missing_perturb(rate: float, generator: torch.Generator) -> Callable:
    def perturb(model: torch.nn.Module, inputs: torch.Tensor, targets: torch.Tensor):
        random_values = torch.rand(
            inputs.shape, generator=generator, dtype=torch.float32
        ).to(inputs.device)
        keep = (random_values >= float(rate)).to(inputs.dtype)
        # Zero is the training-subset mean in standardized feature space.
        return (inputs * keep).detach()
    return perturb


def _param_noise_apply(
    model: torch.nn.Module, rel_std: float, generator: torch.Generator
) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            if not parameter.requires_grad or parameter.numel() < 2:
                continue
            base_std = float(parameter.detach().float().std(unbiased=False).item())
            if not np.isfinite(base_std) or base_std < 1e-12:
                continue
            noise = torch.randn(
                parameter.shape, generator=generator, dtype=torch.float32
            ).to(device=parameter.device, dtype=parameter.dtype)
            parameter.add_(float(rel_std) * base_std * noise)


def _evaluate(
    model: torch.nn.Module,
    loader,
    label_mean: float,
    label_std: float,
    device: torch.device,
    perturb: Callable | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions: list[np.ndarray] = []
    actuals: list[np.ndarray] = []
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=device.type == "cuda")
        targets_device = targets.to(device, non_blocking=device.type == "cuda")
        if perturb is not None:
            inputs = perturb(model, inputs, targets_device)
        with torch.no_grad():
            output = model(inputs).squeeze(-1)
        predictions.append(output.detach().cpu().numpy())
        actuals.append(targets.detach().cpu().numpy())
    if not predictions:
        raise ValueError("The test DataLoader produced no batches.")
    pred = np.concatenate(predictions) * label_std + label_mean
    actual = np.concatenate(actuals) * label_std + label_mean
    return pred, actual


def _load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # PyTorch versions before weights_only was introduced.
        return torch.load(path, map_location=device)


def evaluate_checkpoint(
    checkpoint_path: Path,
    backbone_id: str,
    model_id: str,
    seed: int,
    station_name: str,
    prepared,
    data_cfg: dict[str, Any],
    training_cfg: dict[str, Any],
    device: torch.device,
    test_loader,
    checkpoint_sha256: str,
    data_signature: str,
) -> list[dict[str, Any]]:
    model = _build_backbone(
        model_id=backbone_id,
        prepared=prepared,
        data_cfg=data_cfg,
        training_cfg=training_cfg,
    ).to(device)
    checkpoint = _load_checkpoint(checkpoint_path, device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    original_state = {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
    }

    results: list[dict[str, Any]] = []
    clean_prediction: np.ndarray | None = None
    clean_actual: np.ndarray | None = None
    clean_metrics: dict[str, float] | None = None

    for scenario, level in SCENARIOS:
        scenario_seed = _stable_seed(seed, station_name, scenario, level)
        generator = _cpu_generator(scenario_seed)
        perturb: Callable | None

        if scenario == "clean":
            perturb = None
        elif scenario == "fgsm":
            perturb = _fgsm_perturb(float(level))
        elif scenario == "pgd":
            perturb = _pgd_perturb(float(level), PGD_STEPS, generator)
        elif scenario == "gaussian_noise":
            perturb = _noise_perturb(float(level), generator)
        elif scenario == "missing_data":
            perturb = _missing_perturb(float(level), generator)
        elif scenario == "parameter_injection":
            model.load_state_dict(original_state)
            _param_noise_apply(model, float(level), generator)
            perturb = None
        else:  # pragma: no cover
            raise ValueError(f"Unknown robustness scenario: {scenario}")

        prediction, actual = _evaluate(
            model=model,
            loader=test_loader,
            label_mean=prepared.label_mean,
            label_std=prepared.label_std,
            device=device,
            perturb=perturb,
        )
        metrics = calculate_metrics(prediction, actual)
        if scenario == "clean":
            clean_prediction = prediction.copy()
            clean_actual = actual.copy()
            clean_metrics = metrics.copy()
        if clean_prediction is None or clean_metrics is None:
            raise RuntimeError("Clean scenario must be evaluated before corruptions.")

        prediction_shift = float(np.sqrt(np.mean((prediction - clean_prediction) ** 2)))
        row: dict[str, Any] = {
            "station": station_name,
            "backbone": backbone_id,
            "model": model_id,
            "seed": int(seed),
            "scenario": scenario,
            "level": np.nan if level is None else float(level),
            "scenario_seed": scenario_seed,
            "checkpoint_sha256": checkpoint_sha256,
            "data_signature": data_signature,
            "robustness_protocol_signature": ROBUSTNESS_PROTOCOL_SIGNATURE,
            **metrics,
            "prediction_shift_rmse_vs_clean": prediction_shift,
        }
        for metric in ("RMSE", "MAE", "SMAPE"):
            denominator = abs(float(clean_metrics[metric]))
            row[f"{metric}_degradation_pct"] = (
                (float(metrics[metric]) - float(clean_metrics[metric]))
                / denominator * 100.0
                if denominator > 1e-12 else np.nan
            )
        results.append(row)

        # Restore weights after every parameter-injection case. The original
        # state is also restored before the next scenario to prevent carry-over.
        if scenario == "parameter_injection":
            model.load_state_dict(original_state)
            model.eval()

    del model
    return results


def _write_summary(results_df: pd.DataFrame, output_dir: Path) -> None:
    results_path = output_dir / "robustness_results.csv"
    results_df.to_csv(results_path, index=False, encoding="utf-8-sig")

    numeric_cols = [
        "RMSE", "MAE", "SMAPE", "prediction_shift_rmse_vs_clean",
        "RMSE_degradation_pct", "MAE_degradation_pct", "SMAPE_degradation_pct",
    ]
    grouped = results_df.groupby(
        ["station", "backbone", "model", "scenario", "level"],
        dropna=False,
    )[numeric_cols]
    summary = grouped.agg(["count", "mean", "std"]).reset_index()
    summary.columns = [
        "_".join(str(part) for part in col if str(part))
        if isinstance(col, tuple) else str(col)
        for col in summary.columns
    ]
    summary.to_csv(
        output_dir / "robustness_summary_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )

    parameter_rows = results_df[results_df["scenario"] == "parameter_injection"].copy()
    parameter_rows.to_csv(
        output_dir / "parameter_sensitivity.csv",
        index=False,
        encoding="utf-8-sig",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Matched-seed robustness tests for trained DS-WQF checkpoints."
    )
    parser.add_argument(
        "--config", default=str(PROJECT_ROOT / "configs" / "experiment.yaml")
    )
    parser.add_argument(
        "--backbones", nargs="+",
        default=["lstm", "bilstm", "cnn", "timemixer", "itransformer"],
        choices=["lstm", "bilstm", "cnn", "timemixer", "itransformer"],
    )
    parser.add_argument(
        "--models", nargs="+", default=None,
        help="Checkpoint model IDs; default is each backbone and dual_space_clean_joint.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--stations", nargs="+", default=None)
    parser.add_argument(
        "--output-root", default=str(PROJECT_ROOT / "outputs_10seeds")
    )
    parser.add_argument(
        "--output-dir", default=str(PROJECT_ROOT / "outputs_robustness")
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    base_config = load_config(args.config)
    configured_station_names = {item["name"] for item in base_config["stations"]}
    wanted_stations = set(args.stations) if args.stations else configured_station_names
    unknown_stations = wanted_stations - configured_station_names
    if unknown_stations:
        raise SystemExit(f"Unknown station names: {sorted(unknown_stations)}")
    seeds = args.seeds or [int(seed) for seed in base_config["training"]["seeds"]]
    output_root = Path(args.output_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = select_device({"device": args.device, "require_cuda": False})

    results_path = output_dir / "robustness_results.csv"
    if args.resume and results_path.is_file():
        all_results = pd.read_csv(results_path)
    else:
        all_results = pd.DataFrame()

    def scenario_key(name: str, level: Any):
        return (str(name), None if level is None or pd.isna(level) else round(float(level), 12))

    expected_scenarios = {scenario_key(scenario, level) for scenario, level in SCENARIOS}
    for backbone in args.backbones:
        config_path = PROJECT_ROOT / "configs" / (
            "experiment.yaml" if backbone == "lstm"
            else f"experiment_{backbone}.yaml"
        )
        config = load_config(config_path)
        data_cfg = config["data"]
        training_cfg = config["training"]
        model_ids = args.models or [backbone, "dual_space_clean_joint"]

        for station_cfg in config["stations"]:
            station_name = station_cfg["name"]
            if station_name not in wanted_stations:
                continue
            prepared = prepare_station(station_cfg, data_cfg)
            data_signature = hashlib.sha256(
                (_file_sha256(station_cfg["train_file"]) + _file_sha256(station_cfg["test_file"])).encode("ascii")
            ).hexdigest()
            _, _, test_loader = make_loaders(
                prepared=prepared,
                batch_size=int(training_cfg.get("batch_size", 128)),
                num_workers=0,
                seed=0,
                device=device,
            )

            for model_id, seed in itertools.product(model_ids, seeds):
                checkpoint_path = (
                    output_root / backbone / "main" / station_name / model_id
                    / f"seed_{seed}" / "best_model.pt"
                )
                if not checkpoint_path.is_file():
                    print(f"[missing checkpoint] {checkpoint_path}")
                    continue
                checkpoint_sha256 = _file_sha256(checkpoint_path)

                if args.resume and not all_results.empty:
                    existing = all_results[
                        (all_results["station"] == station_name)
                        & (all_results["backbone"] == backbone)
                        & (all_results["model"] == model_id)
                        & (all_results["seed"] == seed)
                    ]
                    existing_keys = {
                        scenario_key(row.scenario, row.level)
                        for row in existing[["scenario", "level"]].itertuples(index=False)
                    }
                    keys_match = (
                        existing_keys == expected_scenarios
                        and len(existing) == len(expected_scenarios)
                    )
                    signatures_match = (
                        "checkpoint_sha256" in existing.columns
                        and "data_signature" in existing.columns
                        and "robustness_protocol_signature" in existing.columns
                        and existing["checkpoint_sha256"].nunique() == 1
                        and existing["data_signature"].nunique() == 1
                        and str(existing["checkpoint_sha256"].iloc[0]) == checkpoint_sha256
                        and str(existing["data_signature"].iloc[0]) == data_signature
                        and existing["robustness_protocol_signature"].nunique() == 1
                        and str(existing["robustness_protocol_signature"].iloc[0]) == ROBUSTNESS_PROTOCOL_SIGNATURE
                    )
                    if keys_match and signatures_match:
                        print(f"[resume] complete robustness run: {station_name}/{backbone}/{model_id}/seed_{seed}")
                        continue
                    if not existing.empty:
                        all_results = all_results.drop(existing.index)

                print(f"[robustness] {station_name} | {backbone} | {model_id} | seed={seed}")
                seed_everything(int(seed))
                new_rows = evaluate_checkpoint(
                    checkpoint_path=checkpoint_path,
                    backbone_id=backbone,
                    model_id=model_id,
                    seed=int(seed),
                    station_name=station_name,
                    prepared=prepared,
                    data_cfg=data_cfg,
                    training_cfg=training_cfg,
                    device=device,
                    test_loader=test_loader,
                    checkpoint_sha256=checkpoint_sha256,
                    data_signature=data_signature,
                )
                all_results = pd.concat(
                    [all_results, pd.DataFrame(new_rows)], ignore_index=True
                )
                _write_summary(all_results, output_dir)

    if all_results.empty:
        raise SystemExit(
            "No robustness results were produced. Complete the main training runs first."
        )
    _write_summary(all_results, output_dir)
    print("ROBUSTNESS EVALUATION FINISHED")
    print(f"Results: {results_path}")
    print(f"Summary: {output_dir / 'robustness_summary_mean_std.csv'}")
    print(f"Parameter sensitivity: {output_dir / 'parameter_sensitivity.csv'}")


if __name__ == "__main__":
    main()
