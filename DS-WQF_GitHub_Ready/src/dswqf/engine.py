from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW

from .data import PreparedStation, make_loaders, prepare_station
from .metrics import (
    calculate_metrics,
    paired_seed_tests,
    summarize_cost,
    summarize_metrics,
)
from .methods import train_one_batch
from .config import BACKBONE_IDS
from .models import (
    BiLSTMForecaster,
    CNNForecaster,
    ITransformerForecaster,
    LSTMForecaster,
    TimeMixerForecaster,
)
from .tuning import grid_parameter_combinations

RUN_PROTOCOL_VERSION = "dswqf-reviewer-pipeline-v2"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False


def _build_backbone(
    model_id: str,
    prepared: PreparedStation,
    data_cfg: dict[str, Any],
    training_cfg: dict[str, Any],
):
    """Build the configured sequence-to-one backbone for ``model_id``.

    Supported backbone IDs: lstm, bilstm, cnn, timemixer, itransformer.
    All backbones share the same DS-WQF training framework (see methods.py).
    """
    feature_names = list(prepared.feature_names)
    target_name = str(prepared.target_name)
    if target_name not in feature_names:
        raise ValueError(
            f"Target column {target_name!r} is not among the feature columns; "
            "the backbone needs the target channel as an input."
        )
    input_size = len(feature_names)
    target_index = feature_names.index(target_name)

    if model_id == "lstm":
        return LSTMForecaster(
            input_size=input_size,
            hidden_size=int(training_cfg.get("hidden_size", 64)),
            num_layers=int(training_cfg.get("lstm_layers", 1)),
            lstm_dropout=float(training_cfg.get("lstm_dropout", 0.20)),
            fc_dropout=float(training_cfg.get("fc_dropout", 0.20)),
            output_size=1,
        )
    if model_id == "bilstm":
        return BiLSTMForecaster(
            input_size=input_size,
            hidden_size=int(training_cfg.get("hidden_size", 64)),
            num_layers=int(training_cfg.get("lstm_layers", 1)),
            lstm_dropout=float(training_cfg.get("lstm_dropout", 0.20)),
            fc_dropout=float(training_cfg.get("fc_dropout", 0.20)),
            output_size=1,
        )
    if model_id == "cnn":
        return CNNForecaster(
            input_size=input_size,
            channels=int(training_cfg.get("cnn_channels", 64)),
            fc_dropout=float(training_cfg.get("fc_dropout", 0.20)),
            output_size=1,
            pooled_length=int(training_cfg.get("cnn_pooled_length", 16)),
        )
    if model_id == "timemixer":
        return TimeMixerForecaster(
            input_size=input_size,
            seq_len=int(data_cfg.get("sequence_length", 64)),
            pred_len=int(data_cfg.get("forecast_horizon", 1)),
            target_index=target_index,
            d_model=int(training_cfg.get("timemixer_d_model", training_cfg.get("hidden_size", 64))),
            n_scales=int(training_cfg.get("timemixer_n_scales", 3)),
            down_window=int(training_cfg.get("timemixer_down_window", 2)),
            kernel_size=int(training_cfg.get("timemixer_kernel_size", 25)),
            dropout=float(training_cfg.get("timemixer_dropout", 0.2)),
            use_revin=bool(training_cfg.get("timemixer_use_revin", True)),
        )
    if model_id == "itransformer":
        return ITransformerForecaster(
            input_size=input_size,
            seq_len=int(data_cfg.get("sequence_length", 64)),
            pred_len=int(data_cfg.get("forecast_horizon", 1)),
            target_index=target_index,
            d_model=int(training_cfg.get("itransformer_d_model", training_cfg.get("hidden_size", 64))),
            n_heads=int(training_cfg.get("itransformer_n_heads", 8)),
            n_layers=int(training_cfg.get("itransformer_n_layers", 2)),
            d_ff=int(training_cfg.get("itransformer_d_ff", 256)),
            dropout=float(training_cfg.get("itransformer_dropout", 0.1)),
            use_revin=bool(training_cfg.get("itransformer_use_revin", True)),
        )
    raise ValueError(
        f"Unknown backbone ID: {model_id}. Available backbones: {list(BACKBONE_IDS)}"
    )


def _resolve_backbone_id(model_id: str, default_backbone: str = "lstm") -> str:
    """Map any experiment model ID onto its underlying backbone.

    Ablation IDs (fgsm, parameter_only, ...) reuse the experiment's primary
    backbone; backbone IDs are returned unchanged.
    """
    if model_id in BACKBONE_IDS:
        return model_id
    return default_backbone


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def select_device(exp_cfg: dict[str, Any]) -> torch.device:
    requested = str(exp_cfg.get("device", "auto")).lower()
    require_cuda = bool(exp_cfg.get("require_cuda", False))
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but CUDA is not available.")
        return torch.device("cuda:0")
    if requested == "cpu":
        if require_cuda:
            raise ValueError("device=cpu conflicts with require_cuda=true.")
        return torch.device("cpu")
    if requested != "auto":
        raise ValueError("experiment.device must be auto, cuda, or cpu.")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if require_cuda:
        raise RuntimeError("require_cuda is true, but CUDA is not available.")
    return torch.device("cpu")


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader,
    label_mean: float,
    label_std: float,
    device: torch.device,
):
    model.eval()
    pred_scaled, actual_scaled = [], []
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=device.type == "cuda")
        output = model(inputs).squeeze(-1)
        pred_scaled.append(output.detach().cpu().numpy())
        actual_scaled.append(targets.detach().cpu().numpy())
    if not pred_scaled:
        raise ValueError("The evaluation dataset is empty.")
    pred = np.concatenate(pred_scaled) * label_std + label_mean
    actual = np.concatenate(actual_scaled) * label_std + label_mean
    return pred, actual


def _validate_one_epoch(
    model, loader, label_mean, label_std, device
) -> dict[str, float]:
    pred, actual = predict_loader(
        model, loader, label_mean, label_std, device
    )
    return calculate_metrics(pred, actual)


def fit_model(
    model: nn.Module,
    model_id: str,
    train_loader,
    val_loader,
    training_cfg: dict[str, Any],
    method_cfg: dict[str, Any],
    label_mean: float,
    label_std: float,
    device: torch.device,
    checkpoint_path: Path,
):
    criterion = nn.MSELoss()
    optimizer = AdamW(
        model.parameters(),
        lr=float(training_cfg.get("learning_rate", 5e-4)),
        weight_decay=float(training_cfg.get("weight_decay", 1e-5)),
    )
    max_epochs = int(training_cfg.get("max_epochs", 100))
    patience = int(training_cfg.get("patience", 20))
    grad_clip = float(training_cfg.get("grad_clip_norm", 1.0))

    history = []
    best_val_mse = float("inf")
    epochs_without_improvement = 0
    train_seconds = 0.0
    validation_seconds = 0.0
    n_train_samples = len(train_loader.dataset)

    for epoch in range(1, max_epochs + 1):
        model.train()
        running: dict[str, float] = {}
        sample_count = 0

        _sync(device)
        train_start = time.perf_counter()
        for inputs, targets in train_loader:
            batch_stats = train_one_batch(
                model=model,
                inputs=inputs,
                targets=targets,
                optimizer=optimizer,
                criterion=criterion,
                model_id=model_id,
                method_cfg=method_cfg,
                device=device,
                grad_clip_norm=grad_clip,
            )
            batch_size = int(batch_stats["batch_size"])
            sample_count += batch_size
            for key, value in batch_stats.items():
                if key == "batch_size":
                    continue
                running[key] = running.get(key, 0.0) + float(value) * batch_size
        _sync(device)
        epoch_train_seconds = time.perf_counter() - train_start
        train_seconds += epoch_train_seconds

        if sample_count == 0:
            raise ValueError("The training DataLoader produced no batches.")
        train_average = {
            key: value / sample_count for key, value in running.items()
        }

        _sync(device)
        val_start = time.perf_counter()
        val_metrics = _validate_one_epoch(
            model, val_loader, label_mean, label_std, device
        )
        _sync(device)
        epoch_val_seconds = time.perf_counter() - val_start
        validation_seconds += epoch_val_seconds

        record = {
            "epoch": epoch,
            "epoch_train_seconds": epoch_train_seconds,
            "epoch_validation_seconds": epoch_val_seconds,
            **{f"train_{k}": v for k, v in train_average.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(record)

        print(
            f"    epoch {epoch:03d}/{max_epochs} | "
            f"train={train_average.get('total_loss', np.nan):.6f} | "
            f"val RMSE={val_metrics['RMSE']:.6f} | "
            f"val MAE={val_metrics['MAE']:.6f}"
        )

        val_mse = val_metrics["RMSE"] ** 2
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_validation_metrics": val_metrics,
                    "model_id": model_id,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"    early stopping: no validation improvement for {patience} epochs")
                break

    if not checkpoint_path.is_file():
        raise RuntimeError(f"Model checkpoint was not created: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return {
        "history": history,
        "best_epoch": int(checkpoint["epoch"]),
        "train_seconds": float(train_seconds),
        "validation_seconds": float(validation_seconds),
        "epochs_run": len(history),
        "train_samples_per_second": float(
            (n_train_samples * len(history)) / max(train_seconds, 1e-12)
        ),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)


def _run_signature(payload: dict[str, Any]) -> str:
    """Stable fingerprint used to prevent mixing incompatible resumed runs."""
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_completed_run(run_root: Path, expected_signature: str):
    """Return persisted run artifacts when a matching complete run exists."""
    required = [
        run_root / "best_model.pt",
        run_root / "metrics.json",
        run_root / "cost.json",
        run_root / "predictions.csv",
        run_root / "training_history.csv",
        run_root / "run_config.json",
    ]
    if not all(path.is_file() for path in required):
        return None
    try:
        with (run_root / "run_config.json").open("r", encoding="utf-8") as f:
            run_config = json.load(f)
        if run_config.get("run_signature") != expected_signature:
            return None
        with (run_root / "metrics.json").open("r", encoding="utf-8") as f:
            metrics = json.load(f)
        with (run_root / "cost.json").open("r", encoding="utf-8") as f:
            cost = json.load(f)
        predictions = pd.read_csv(run_root / "predictions.csv")
        history = pd.read_csv(run_root / "training_history.csv")
        if predictions.empty or history.empty:
            return None
        return metrics, cost, predictions, history
    except Exception:
        return None



def tune_station_hyperparameters(
    prepared: PreparedStation,
    station_cfg: dict[str, Any],
    data_cfg: dict[str, Any],
    training_cfg: dict[str, Any],
    tuning_cfg: dict[str, Any],
    device: torch.device,
    station_root: Path,
    backbone_id: str = "lstm",
) -> dict[str, float]:
    """Grid-search epsilon_f, epsilon_s, and lambda_s using validation data only."""
    tuning_root = station_root / "tuning"
    tuning_root.mkdir(parents=True, exist_ok=True)
    values = [float(value) for value in tuning_cfg.get("values", [0.01, 0.05])]
    seeds = [int(seed) for seed in tuning_cfg.get("seeds", training_cfg["seeds"])]
    combinations = grid_parameter_combinations(values)
    print(
        f"  GRID SEARCH | {len(combinations)} combinations x {len(seeds)} seeds "
        f"= {len(combinations) * len(seeds)} validation runs"
    )

    seed_rows: list[dict[str, Any]] = []
    candidate_summaries: list[dict[str, Any]] = []
    validation_base = prepared.validation_metadata.copy()

    for candidate_index, params in enumerate(combinations):
        candidate_name = f"candidate_{candidate_index:04d}"
        candidate_root = tuning_root / candidate_name
        candidate_root.mkdir(parents=True, exist_ok=True)
        _write_json(candidate_root / "candidate_config.json", {
            "station": prepared.station_name,
            "candidate": candidate_name,
            "candidate_index": candidate_index,
            "model": "dual_space_clean_joint",
            "backbone": backbone_id,
            "parameters": params,
            "seeds": seeds,
            "selection_split": "validation",
        })
        print(
            f"  Candidate {candidate_index + 1}/{len(combinations)}: "
            f"{params}"
        )
        candidate_metric_rows = []

        for seed in seeds:
            seed_everything(seed)
            run_root = candidate_root / f"seed_{seed}"
            run_root.mkdir(parents=True, exist_ok=True)
            checkpoint_path = run_root / "best_model.pt"

            train_loader, val_loader, _ = make_loaders(
                prepared=prepared,
                batch_size=int(training_cfg.get("batch_size", 128)),
                num_workers=int(training_cfg.get("num_workers", 0)),
                seed=seed,
                device=device,
            )
            model = _build_backbone(
                model_id=backbone_id,
                prepared=prepared,
                data_cfg=data_cfg,
                training_cfg=training_cfg,
            ).to(device)
            method_cfg = {
                **params,
                "tau": float(training_cfg.get("tau", 1e-12)),
            }
            fit = fit_model(
                model=model,
                model_id="dual_space_clean_joint",
                train_loader=train_loader,
                val_loader=val_loader,
                training_cfg=training_cfg,
                method_cfg=method_cfg,
                label_mean=prepared.label_mean,
                label_std=prepared.label_std,
                device=device,
                checkpoint_path=checkpoint_path,
            )
            predictions, _ = predict_loader(
                model, val_loader, prepared.label_mean, prepared.label_std, device
            )
            actuals = validation_base["actual"].to_numpy(dtype=float)
            if len(predictions) != len(validation_base):
                raise RuntimeError(
                    "Validation predictions and validation metadata have different lengths."
                )
            metrics = calculate_metrics(predictions, actuals)

            records = validation_base.copy()
            records.insert(0, "seed", seed)
            records.insert(0, "candidate", candidate_name)
            records["prediction"] = predictions
            records["signed_error"] = predictions - actuals
            records["absolute_error"] = np.abs(predictions - actuals)
            for key, value in params.items():
                records[key] = value
            records.to_csv(
                run_root / "validation_records.csv",
                index=False,
                encoding="utf-8-sig",
            )
            pd.DataFrame(fit["history"]).to_csv(
                run_root / "training_history.csv",
                index=False,
                encoding="utf-8-sig",
            )
            metric_row = {
                "station": prepared.station_name,
                "candidate": candidate_name,
                "candidate_index": candidate_index,
                "seed": seed,
                **params,
                **metrics,
                "best_epoch": int(fit["best_epoch"]),
                "epochs_run": int(fit["epochs_run"]),
                "train_seconds": float(fit["train_seconds"]),
                "validation_seconds": float(fit["validation_seconds"]),
            }
            _write_json(run_root / "metrics.json", metric_row)
            _write_json(run_root / "run_config.json", {
                "station": station_cfg,
                "model": "dual_space_clean_joint",
                "seed": seed,
                "data": data_cfg,
                "training": training_cfg,
                "method": method_cfg,
                "candidate_index": candidate_index,
                "candidate": candidate_name,
                "validation_only_selection": True,
            })
            candidate_metric_rows.append(metric_row)
            seed_rows.append(metric_row)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        candidate_df = pd.DataFrame(candidate_metric_rows)
        summary = {
            "station": prepared.station_name,
            "candidate": candidate_name,
            "candidate_index": candidate_index,
            **params,
        }
        for metric in ("RMSE", "MAE", "SMAPE"):
            summary[f"{metric}_mean"] = float(candidate_df[metric].mean())
            summary[f"{metric}_std"] = float(candidate_df[metric].std(ddof=1))
        summary["n_seeds"] = int(candidate_df["seed"].nunique())
        candidate_summaries.append(summary)

    seed_results = pd.DataFrame(seed_rows)
    summary_df = pd.DataFrame(candidate_summaries)
    for metric in ("RMSE", "MAE", "SMAPE"):
        summary_df[f"{metric}_rank"] = summary_df[f"{metric}_mean"].rank(
            method="min", ascending=True
        )
    rank_columns = [f"{metric}_rank" for metric in ("RMSE", "MAE", "SMAPE")]
    summary_df["composite_rank_score"] = summary_df[rank_columns].mean(axis=1)
    summary_df = summary_df.sort_values(
        ["composite_rank_score", "RMSE_mean", "MAE_mean", "SMAPE_mean"],
        ascending=True,
    ).reset_index(drop=True)
    summary_df["composite_rank"] = np.arange(1, len(summary_df) + 1)

    seed_results.to_csv(
        tuning_root / "grid_search_seed_results.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary_df.to_csv(
        tuning_root / "grid_search_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    best = summary_df.iloc[0]
    best_params = {
        key: float(best[key])
        for key in ("epsilon_f", "epsilon_s", "lambda_s")
    }
    best_payload = {
        "station": prepared.station_name,
        "selection_model": "dual_space_clean_joint",
        "selection_split": "validation",
        "selection_rule": "lowest mean rank across validation RMSE, MAE, and SMAPE; tie-break by RMSE, MAE, SMAPE",
        "values": values,
        "n_combinations": len(combinations),
        "seeds": seeds,
        "n_runs": len(combinations) * len(seeds),
        "best_parameters": best_params,
        "best_validation_metrics_mean": {
            metric: float(best[f"{metric}_mean"])
            for metric in ("RMSE", "MAE", "SMAPE")
        },
        "best_validation_metrics_std": {
            metric: float(best[f"{metric}_std"])
            for metric in ("RMSE", "MAE", "SMAPE")
        },
        "composite_rank_score": float(best["composite_rank_score"]),
        "warning": "Parameters were selected using validation data only. Test data must not be used for parameter selection.",
    }
    _write_json(tuning_root / "best_hyperparameters.json", best_payload)

    best_by_metric = {}
    for metric in ("RMSE", "MAE", "SMAPE"):
        row = summary_df.sort_values(f"{metric}_mean", ascending=True).iloc[0]
        best_by_metric[metric] = {
            "parameters": {
                key: float(row[key])
                for key in ("epsilon_f", "epsilon_s", "lambda_s")
            },
            "mean": float(row[f"{metric}_mean"]),
            "std": float(row[f"{metric}_std"]),
        }
    _write_json(tuning_root / "best_by_metric.json", best_by_metric)
    print(f"  BEST VALIDATION PARAMETERS: {best_params}")
    print(
        "  BEST VALIDATION MEAN: "
        + ", ".join(
            f"{metric}={best_payload['best_validation_metrics_mean'][metric]:.6f}"
            for metric in ("RMSE", "MAE", "SMAPE")
        )
    )
    return best_params

def run_experiments(
    config: dict[str, Any], tune_only: bool = False, resume: bool = False
) -> Path:
    exp_cfg = config["experiment"]
    data_cfg = config["data"]
    training_cfg = config["training"]
    output_root = Path(exp_cfg["output_dir"])
    output_root.mkdir(parents=True, exist_ok=True)

    device = select_device(exp_cfg)
    # Fail before training if any configured station workbook is missing.
    for station_cfg in config["stations"]:
        for file_key in ("train_file", "test_file"):
            source_path = Path(station_cfg[file_key])
            if not source_path.is_file():
                kind = "train" if file_key == "train_file" else "test"
                expected = Path(__file__).resolve().parents[2] / "data" / kind / f"{station_cfg['name']}_{kind}.xlsx"
                raise FileNotFoundError(
                    f"Missing {file_key} for station {station_cfg['name']}: {source_path}. "
                    f"Expected the bundled workbook at: {expected}. "
                    "Check that you extracted the complete ZIP, including data/train and data/test."
                )
    model_ids = list(exp_cfg.get("models", [
        "lstm", "dual_space_clean_joint"
    ]))
    # The primary backbone: first backbone ID configured, used by the ablation
    # variants (fgsm / parameter_only / ...) and by method-parameter tuning.
    default_backbone = str(
        exp_cfg.get("backbone")
        or next((model_id for model_id in model_ids if model_id in BACKBONE_IDS), "lstm")
    )
    if default_backbone not in BACKBONE_IDS:
        raise ValueError(
            f"Invalid experiment.backbone={default_backbone!r}; "
            f"expected one of {list(BACKBONE_IDS)}."
        )
    seeds = [int(s) for s in training_cfg["seeds"]]

    print("=" * 76)
    print(f"DS-WQF experiment | device={device} | stations={len(config['stations'])}")
    print(f"models={model_ids}")
    print(f"seeds={seeds}")
    print("=" * 76)

    _write_json(output_root / "system_info.json", {
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda_version": torch.version.cuda,
    })

    all_metric_rows = []
    all_cost_rows = []
    all_prediction_frames = []
    all_history_frames = []

    # Required execution order: station -> model -> seed.
    for station_cfg in config["stations"]:
        station_name = str(station_cfg["name"])
        print(f"\n{'#' * 76}\nSTATION: {station_name}\n{'#' * 76}")
        prepared = prepare_station(station_cfg, data_cfg)
        input_file_hashes = {
            "train_file_sha256": _file_sha256(station_cfg["train_file"]),
            "test_file_sha256": _file_sha256(station_cfg["test_file"]),
        }
        station_root = output_root / station_name
        station_root.mkdir(parents=True, exist_ok=True)
        _write_json(station_root / "preprocessing.json", {
            "station": station_name,
            "feature_columns": data_cfg["feature_columns"],
            "target_column": data_cfg["target_column"],
            "id_column": data_cfg.get("id_column"),
            "time_column": data_cfg.get("time_column"),
            "feature_count": len(prepared.feature_names),
            "sequence_length": int(data_cfg.get("sequence_length", 64)),
            "forecast_horizon": int(data_cfg.get("forecast_horizon", 1)),
            "train_ratio": float(data_cfg.get("train_ratio", 0.8)),
            "feature_mean": prepared.feature_scaler.mean_.tolist(),
            "feature_scale": prepared.feature_scaler.scale_.tolist(),
            "target_mean": prepared.label_mean,
            "target_std": prepared.label_std,
            "train_workbook_rows_after_cleaning": prepared.n_train_rows,
            "train_targets": prepared.n_train_targets,
            "validation_targets": prepared.n_val_targets,
            "test_targets": prepared.n_test_targets,
        })

        print(
            f"rows={prepared.n_train_rows}, "
            f"train_targets={prepared.n_train_targets}, "
            f"val_targets={prepared.n_val_targets}, "
            f"test_targets={prepared.n_test_targets}"
        )

        best_station_params = None
        tuning_cfg = config.get("tuning", {})
        if tuning_cfg.get("enabled", False):
            best_station_params = tune_station_hyperparameters(
                prepared=prepared,
                station_cfg=station_cfg,
                data_cfg=data_cfg,
                training_cfg=training_cfg,
                tuning_cfg=tuning_cfg,
                device=device,
                station_root=station_root,
                backbone_id=default_backbone,
            )
        if tune_only:
            continue

        for model_id in model_ids:
            print(f"\n--- {station_name} | {model_id} ---")
            model_root = station_root / model_id
            model_root.mkdir(parents=True, exist_ok=True)

            for seed in seeds:
                print(f"\n  [{station_name}] {model_id} | seed={seed}")
                seed_everything(seed)

                run_root = model_root / f"seed_{seed}"
                run_root.mkdir(parents=True, exist_ok=True)
                checkpoint_path = run_root / "best_model.pt"

                selected_method_params = best_station_params or {
                    "epsilon_f": float(training_cfg.get("epsilon_f", 0.01)),
                    "epsilon_s": float(training_cfg.get("epsilon_s", 0.01)),
                    "lambda_s": float(training_cfg.get("lambda_s", 0.01)),
                }
                method_cfg = {
                    **selected_method_params,
                    "tau": float(training_cfg.get("tau", 1e-12)),
                }
                if model_id == "fgsm":
                    method_cfg["lambda_f_ablation"] = float(
                        training_cfg.get("lambda_f_ablation", 0.01)
                    )
                signature_payload = {
                    "protocol_version": RUN_PROTOCOL_VERSION,
                    "station": station_cfg,
                    "input_file_hashes": input_file_hashes,
                    "backbone": default_backbone,
                    "model": model_id,
                    "seed": seed,
                    "data": data_cfg,
                    "training": training_cfg,
                    "method": method_cfg,
                }
                signature = _run_signature(signature_payload)
                if resume:
                    completed = _load_completed_run(run_root, signature)
                    if completed is not None:
                        metric_row, cost, pred_df, history_df = completed
                        all_metric_rows.append(metric_row)
                        all_cost_rows.append(cost)
                        all_prediction_frames.append(pred_df)
                        all_history_frames.append(history_df)
                        print(f"  [resume] verified completed run: {run_root}")
                        continue
                    print(f"  [resume] no matching complete result; running: {run_root}")

                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)

                train_loader, val_loader, test_loader = make_loaders(
                    prepared=prepared,
                    batch_size=int(training_cfg.get("batch_size", 128)),
                    num_workers=int(training_cfg.get("num_workers", 0)),
                    seed=seed,
                    device=device,
                )

                model = _build_backbone(
                    model_id=_resolve_backbone_id(model_id, default_backbone),
                    prepared=prepared,
                    data_cfg=data_cfg,
                    training_cfg=training_cfg,
                ).to(device)

                trainable_parameters = sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                )

                reported_method_params = {
                    "epsilon_f": (
                        float(method_cfg.get("epsilon_f", 0.01))
                        if model_id in {
                            "fgsm", "fgsm_guided_parameter_only",
                            "dual_space_clean_joint"
                        } else np.nan
                    ),
                    "epsilon_s": (
                        float(method_cfg.get("epsilon_s", 0.01))
                        if model_id in {
                            "parameter_only", "fgsm_guided_parameter_only",
                            "dual_space_clean_joint"
                        } else np.nan
                    ),
                    "lambda_s": (
                        float(method_cfg.get("lambda_s", 0.01))
                        if model_id in {
                            "parameter_only", "fgsm_guided_parameter_only",
                            "dual_space_clean_joint"
                        } else np.nan
                    ),
                    "lambda_f_ablation": (
                        float(method_cfg["lambda_f_ablation"])
                        if model_id == "fgsm" else np.nan
                    ),
                }

                fit = fit_model(
                    model=model,
                    model_id=model_id,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    training_cfg=training_cfg,
                    method_cfg=method_cfg,
                    label_mean=prepared.label_mean,
                    label_std=prepared.label_std,
                    device=device,
                    checkpoint_path=checkpoint_path,
                )

                _sync(device)
                test_start = time.perf_counter()
                predictions, _actuals_from_scaled_loader = predict_loader(
                    model,
                    test_loader,
                    prepared.label_mean,
                    prepared.label_std,
                    device,
                )
                _sync(device)
                test_seconds = time.perf_counter() - test_start
                # Use the original workbook values for exact table/metric consistency.
                actuals = prepared.test_metadata["actual"].to_numpy(dtype=float)
                metrics = calculate_metrics(predictions, actuals)

                pred_df = prepared.test_metadata.copy()
                if len(pred_df) != len(predictions):
                    raise RuntimeError(
                        f"Prediction and test metadata lengths do not match: {len(pred_df)} vs {len(predictions)}"
                    )
                pred_df.insert(0, "seed", seed)
                pred_df.insert(0, "model", model_id)
                pred_df.insert(0, "station", station_name)
                pred_df["prediction"] = predictions
                pred_df["signed_error"] = predictions - actuals
                pred_df["absolute_error"] = np.abs(predictions - actuals)
                for parameter_name, parameter_value in reported_method_params.items():
                    pred_df[parameter_name] = parameter_value
                pred_path = run_root / "predictions.csv"
                pred_df.to_csv(pred_path, index=False, encoding="utf-8-sig")

                history_df = pd.DataFrame(fit["history"])
                history_df.insert(0, "seed", seed)
                history_df.insert(0, "model", model_id)
                history_df.insert(0, "station", station_name)
                history_df.to_csv(
                    run_root / "training_history.csv",
                    index=False,
                    encoding="utf-8-sig",
                )
                all_history_frames.append(history_df)

                peak_gpu_mb = (
                    float(torch.cuda.max_memory_allocated(device) / 1024**2)
                    if device.type == "cuda"
                    else np.nan
                )
                cost = {
                    "station": station_name,
                    "model": model_id,
                    "seed": seed,
                    "train_seconds": fit["train_seconds"],
                    "validation_seconds": fit["validation_seconds"],
                    "total_fit_seconds": fit["train_seconds"] + fit["validation_seconds"],
                    "test_seconds": float(test_seconds),
                    "inference_ms_per_sample": float(
                        test_seconds / max(len(predictions), 1) * 1000.0
                    ),
                    "train_samples_per_second": fit["train_samples_per_second"],
                    "peak_gpu_memory_mb": peak_gpu_mb,
                    "trainable_parameters": int(trainable_parameters),
                    "epochs_run": int(fit["epochs_run"]),
                    "best_epoch": int(fit["best_epoch"]),
                    "device": str(device),
                    "epsilon_f": reported_method_params["epsilon_f"],
                    "epsilon_s": reported_method_params["epsilon_s"],
                    "lambda_f_ablation": reported_method_params["lambda_f_ablation"],
                    "lambda_s": reported_method_params["lambda_s"],
                }
                metric_row = {
                    "station": station_name,
                    "model": model_id,
                    "seed": seed,
                    **metrics,
                    "best_epoch": int(fit["best_epoch"]),
                    "epsilon_f": reported_method_params["epsilon_f"],
                    "epsilon_s": reported_method_params["epsilon_s"],
                    "lambda_f_ablation": reported_method_params["lambda_f_ablation"],
                    "lambda_s": reported_method_params["lambda_s"],
                }
                _write_json(run_root / "metrics.json", metric_row)
                _write_json(run_root / "cost.json", cost)
                _write_json(run_root / "run_config.json", {
                    **signature_payload,
                    "run_signature": signature,
                    "device": str(device),
                })

                all_metric_rows.append(metric_row)
                all_cost_rows.append(cost)
                all_prediction_frames.append(pred_df)

                print(
                    f"  TEST | RMSE={metrics['RMSE']:.6f} | "
                    f"MAE={metrics['MAE']:.6f} | SMAPE={metrics['SMAPE']:.4f}% | "
                    f"train={fit['train_seconds']:.2f}s | "
                    f"inference={cost['inference_ms_per_sample']:.4f}ms/sample"
                )

                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    if tune_only:
        print("\nGRID SEARCH FINISHED")
        print(f"Tuning results saved under: {output_root.resolve()}")
        return output_root

    metrics_df = pd.DataFrame(all_metric_rows)
    cost_df = pd.DataFrame(all_cost_rows)
    predictions_df = pd.concat(all_prediction_frames, ignore_index=True)
    history_df_all = (
        pd.concat(all_history_frames, ignore_index=True)
        if all_history_frames
        else pd.DataFrame()
    )

    tables_dir = output_root / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(
        tables_dir / "metrics_by_seed.csv", index=False, encoding="utf-8-sig"
    )
    cost_df.to_csv(
        tables_dir / "cost_by_seed.csv", index=False, encoding="utf-8-sig"
    )
    predictions_df.to_csv(
        tables_dir / "predictions_all_runs.csv", index=False, encoding="utf-8-sig"
    )
    predictions_df.to_csv(
        output_root / "predictions_actual_vs_predicted.csv",
        index=False,
        encoding="utf-8-sig",
    )
    metrics_df.to_csv(
        output_root / "metrics_by_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )
    if not history_df_all.empty:
        history_df_all.to_csv(
            tables_dir / "training_history_all_runs.csv",
            index=False,
            encoding="utf-8-sig",
        )
        history_df_all.to_csv(
            output_root / "training_history_all_runs.csv",
            index=False,
            encoding="utf-8-sig",
        )

    metrics_summary = summarize_metrics(metrics_df)
    metrics_summary.to_csv(
        tables_dir / "metrics_summary_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )
    # Compact final table: one row per station and model, with mean +/- SD.
    final_metric_columns = [
        "station", "model", "n_runs",
        "RMSE_mean", "RMSE_std", "RMSE_mean_plus_minus_std",
        "MAE_mean", "MAE_std", "MAE_mean_plus_minus_std",
        "SMAPE_mean", "SMAPE_std", "SMAPE_mean_plus_minus_std",
    ]
    final_metrics = metrics_summary[final_metric_columns].copy()
    final_metrics.to_csv(
        tables_dir / "model_metrics_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )
    cost_summary = summarize_cost(cost_df)
    cost_summary.to_csv(
        tables_dir / "cost_summary_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Mean and standard deviation of each test-time prediction across seeds.
    pred_summary = (
        predictions_df.groupby(
            ["station", "model", "test_source_row", "timestamp"], dropna=False
        )
        .agg(
            actual=("actual", "first"),
            prediction_mean=("prediction", "mean"),
            prediction_std=("prediction", "std"),
        )
        .reset_index()
    )
    # With one seed, prediction variability across seeds is not estimable.
    pred_summary["absolute_error_of_mean"] = np.abs(
        pred_summary["prediction_mean"] - pred_summary["actual"]
    )
    pred_summary.to_csv(
        tables_dir / "predictions_mean_across_seeds.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Export station-specific CSV tables and a multi-sheet Excel workbook.
    for station_cfg in config["stations"]:
        station_name = str(station_cfg["name"])
        station_root = output_root / station_name
        station_metrics = metrics_df[metrics_df["station"] == station_name].copy()
        station_cost = cost_df[cost_df["station"] == station_name].copy()
        station_predictions = predictions_df[
            predictions_df["station"] == station_name
        ].copy()
        station_prediction_summary = pred_summary[
            pred_summary["station"] == station_name
        ].copy()
        station_metric_summary = metrics_summary[
            metrics_summary["station"] == station_name
        ].copy()
        station_cost_summary = cost_summary[
            cost_summary["station"] == station_name
        ].copy()

        station_predictions.to_csv(
            station_root / "predictions_all_runs.csv",
            index=False,
            encoding="utf-8-sig",
        )
        station_prediction_summary.to_csv(
            station_root / "predictions_mean_across_seeds.csv",
            index=False,
            encoding="utf-8-sig",
        )
        station_metrics.to_csv(
            station_root / "metrics_by_seed.csv",
            index=False,
            encoding="utf-8-sig",
        )
        station_metric_summary.to_csv(
            station_root / "metrics_summary_mean_std.csv",
            index=False,
            encoding="utf-8-sig",
        )
        station_metric_summary[final_metric_columns].to_csv(
            station_root / "model_metrics_mean_std.csv",
            index=False,
            encoding="utf-8-sig",
        )
        # Long-form table contains one actual/predicted pair for every model and seed.
        station_predictions.to_csv(
            station_root / "predictions_actual_vs_predicted.csv",
            index=False,
            encoding="utf-8-sig",
        )
        station_cost.to_csv(
            station_root / "cost_by_seed.csv",
            index=False,
            encoding="utf-8-sig",
        )
        station_cost_summary.to_csv(
            station_root / "cost_summary_mean_std.csv",
            index=False,
            encoding="utf-8-sig",
        )
        with pd.ExcelWriter(
            station_root / "station_results.xlsx", engine="openpyxl"
        ) as writer:
            station_predictions.to_excel(
                writer, sheet_name="Predictions_By_Seed", index=False
            )
            station_prediction_summary.to_excel(
                writer, sheet_name="Prediction_Mean", index=False
            )
            station_metrics.to_excel(
                writer, sheet_name="Metrics_By_Seed", index=False
            )
            station_metric_summary.to_excel(
                writer, sheet_name="Metrics_Mean_SD", index=False
            )
            station_metric_summary[final_metric_columns].to_excel(
                writer, sheet_name="Model_Summary", index=False
            )
            station_cost.to_excel(
                writer, sheet_name="Cost_By_Seed", index=False
            )
            station_cost_summary.to_excel(
                writer, sheet_name="Cost_Mean_SD", index=False
            )

    # Optional paired-seed tests against the full two-branch DS-WQF model.
    tests_df = paired_seed_tests(
        metrics_df,
        reference_model=str(exp_cfg.get(
            "reference_model", "dual_space_clean_joint"
        )),
    )
    if not tests_df.empty:
        tests_df.to_csv(
            tables_dir / "paired_seed_significance_tests.csv",
            index=False,
            encoding="utf-8-sig",
        )

    # Persist the exact configuration used for this experiment.
    import yaml
    with (output_root / "resolved_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)


    # One consolidated workbook containing the complete seed-level experiment.
    def _flatten_config(prefix: str, value: Any, rows: list[dict[str, str]]) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                next_prefix = f"{prefix}.{key}" if prefix else str(key)
                _flatten_config(next_prefix, child, rows)
        elif isinstance(value, list):
            rows.append({"setting": prefix, "value": json.dumps(value, ensure_ascii=False)})
        else:
            rows.append({"setting": prefix, "value": str(value)})

    config_rows: list[dict[str, str]] = []
    _flatten_config("", config, config_rows)
    station_label = "-".join(str(item["name"]) for item in config["stations"])
    if len(seeds) == 1:
        run_label = f"seed_{seeds[0]}"
    else:
        run_label = f"{len(seeds)}seeds"
    consolidated_xlsx = output_root / f"{station_label}_{run_label}_results.xlsx"
    with pd.ExcelWriter(consolidated_xlsx, engine="openpyxl") as writer:
        metrics_df.to_excel(writer, sheet_name="Metrics_By_Seed", index=False)
        metrics_summary.to_excel(writer, sheet_name="Metrics_Summary", index=False)
        predictions_df.to_excel(writer, sheet_name="Predictions_Actual", index=False)
        if not history_df_all.empty:
            history_df_all.to_excel(writer, sheet_name="Training_History", index=False)
        cost_df.to_excel(writer, sheet_name="Runtime_Cost", index=False)
        pd.DataFrame(config_rows).to_excel(writer, sheet_name="Configuration", index=False)
        for worksheet in writer.book.worksheets:
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions
            for column_cells in worksheet.columns:
                max_length = max(
                    (len(str(cell.value)) for cell in column_cells if cell.value is not None),
                    default=10,
                )
                worksheet.column_dimensions[column_cells[0].column_letter].width = min(
                    max(max_length + 2, 12), 42
                )

    print("\n" + "=" * 76)
    print("EXPERIMENT FINISHED")
    print(f"Results saved to: {output_root.resolve()}")
    print(f"Metrics summary: {tables_dir / 'metrics_summary_mean_std.csv'}")
    print(f"Cost summary: {tables_dir / 'cost_summary_mean_std.csv'}")
    print(f"Prediction table: {tables_dir / 'predictions_all_runs.csv'}")
    print(f"Consolidated Excel: {consolidated_xlsx}")
    print("=" * 76)
    return output_root
