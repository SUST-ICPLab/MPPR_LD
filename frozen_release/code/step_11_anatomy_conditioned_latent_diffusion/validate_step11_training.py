#!/usr/bin/env python
"""Validate Step 11 training artifacts and summarize training behavior."""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any


def json_sanitize(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value).replace("\\", "/")
    if isinstance(value, dict):
        return {str(k): json_sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_sanitize(v) for v in value]
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_sanitize(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def resolve_latest_run(output_dir: Path) -> Path:
    latest_path = output_dir / "latest_run.txt"
    if not latest_path.exists():
        raise FileNotFoundError(f"latest_run.txt not found: {latest_path}")
    run_text = latest_path.read_text(encoding="utf-8-sig").strip()
    if not run_text:
        raise RuntimeError(f"latest_run.txt is empty: {latest_path}")
    run_dir = Path(run_text)
    if not run_dir.is_absolute() and not run_dir.exists():
        run_dir = output_dir / run_dir.name
    if not run_dir.exists():
        raise FileNotFoundError(f"Resolved latest run directory does not exist: {run_dir}")
    return run_dir


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else math.nan


def summarize_history(history: list[dict[str, Any]], window: int) -> dict[str, Any]:
    if not history:
        raise RuntimeError("training_history.json has an empty history list.")
    best = min(history, key=lambda row: float(row["val_noise_mse"]))
    last = history[-1]
    first_window = history[: min(window, len(history))]
    last_window = history[-min(window, len(history)) :]
    return {
        "epoch_count": int(len(history)),
        "best_epoch": int(best["epoch"]),
        "best_train_noise_mse": float(best["train_noise_mse"]),
        "best_val_noise_mse": float(best["val_noise_mse"]),
        "last_epoch": int(last["epoch"]),
        "last_train_noise_mse": float(last["train_noise_mse"]),
        "last_val_noise_mse": float(last["val_noise_mse"]),
        "first_window_size": int(len(first_window)),
        "first_window_train_mean": mean([float(row["train_noise_mse"]) for row in first_window]),
        "first_window_val_mean": mean([float(row["val_noise_mse"]) for row in first_window]),
        "last_window_size": int(len(last_window)),
        "last_window_train_mean": mean([float(row["train_noise_mse"]) for row in last_window]),
        "last_window_val_mean": mean([float(row["val_noise_mse"]) for row in last_window]),
    }


def validate_artifacts(
    run_dir: Path,
    dataset_summary_path: Path,
    expected_epochs: int | None,
    window: int,
) -> dict[str, Any]:
    run_config = read_json(run_dir / "run_config.json")
    history_payload = read_json(run_dir / "training_history.json")
    dataset_summary = read_json(dataset_summary_path)
    history = history_payload.get("history") or []
    history_summary = summarize_history(history, window)

    best_checkpoint = run_dir / "checkpoints" / "best.pt"
    latent_norm = run_dir / "latent_normalization.pt"
    configured_epochs = int(run_config.get("epochs", 0)) or None
    target_epochs = expected_epochs or configured_epochs
    complete_epoch_count = bool(target_epochs and history_summary["epoch_count"] >= target_epochs)
    final_epoch_matches = bool(target_epochs and history_summary["last_epoch"] >= target_epochs)
    has_best_checkpoint = best_checkpoint.exists() and best_checkpoint.stat().st_size > 0
    has_latent_normalization = latent_norm.exists() and latent_norm.stat().st_size > 0
    condition_shape = dataset_summary.get("condition_shape") or run_config.get("condition_shape") or []
    condition_channels_ok = len(condition_shape) == 4 and int(condition_shape[0]) == 2
    latent_count_ok = int(dataset_summary.get("num_cases", 0)) == int(run_config.get("num_latents", -1))
    val_overfit_late = (
        history_summary["last_window_val_mean"] > history_summary["first_window_val_mean"] * 1.5
        and history_summary["last_window_train_mean"] < history_summary["first_window_train_mean"]
    )

    success = all(
        [
            complete_epoch_count,
            final_epoch_matches,
            has_best_checkpoint,
            has_latent_normalization,
            condition_channels_ok,
            latent_count_ok,
            math.isfinite(history_summary["best_val_noise_mse"]),
        ]
    )
    return {
        "validated_at": datetime.now().isoformat(timespec="seconds"),
        "success": bool(success),
        "status": "success_with_late_overfitting" if success and val_overfit_late else ("success" if success else "failed"),
        "run_dir": run_dir,
        "dataset_summary_path": dataset_summary_path,
        "checks": {
            "complete_epoch_count": complete_epoch_count,
            "final_epoch_matches": final_epoch_matches,
            "has_best_checkpoint": has_best_checkpoint,
            "best_checkpoint_size_bytes": best_checkpoint.stat().st_size if best_checkpoint.exists() else 0,
            "has_latent_normalization": has_latent_normalization,
            "condition_channels_ok": condition_channels_ok,
            "latent_count_ok": latent_count_ok,
            "late_overfitting_flag": bool(val_overfit_late),
        },
        "history_summary": history_summary,
        "run_config_summary": {
            "epochs": run_config.get("epochs"),
            "batch_size": run_config.get("batch_size"),
            "learning_rate": run_config.get("learning_rate"),
            "model_channels": run_config.get("model_channels"),
            "timesteps": run_config.get("timesteps"),
            "train_count": run_config.get("train_count"),
            "val_count": run_config.get("val_count"),
            "conditioning": run_config.get("conditioning"),
        },
        "dataset_summary": dataset_summary,
        "recommendation": {
            "checkpoint_for_sampling": best_checkpoint,
            "use_best_checkpoint": True,
            "reason": "Validation loss rises late in training; best.pt is the appropriate checkpoint for sampling and evaluation."
            if val_overfit_late
            else "best.pt has the lowest validation noise MSE and should be used for sampling and evaluation.",
        },
    }


def write_report(path: Path, summary: dict[str, Any]) -> None:
    h = summary["history_summary"]
    checks = summary["checks"]
    ds = summary["dataset_summary"]
    lines = [
        "# Step 11 Training Validation Report",
        "",
        f"- validated_at: {summary['validated_at']}",
        f"- status: `{summary['status']}`",
        f"- run_dir: `{summary['run_dir']}`",
        "",
        "## Training Result",
        "",
        f"- epoch_count: {h['epoch_count']}",
        f"- best_epoch: {h['best_epoch']}",
        f"- best_val_noise_mse: {h['best_val_noise_mse']:.6f}",
        f"- best_train_noise_mse: {h['best_train_noise_mse']:.6f}",
        f"- last_epoch: {h['last_epoch']}",
        f"- last_val_noise_mse: {h['last_val_noise_mse']:.6f}",
        f"- last_train_noise_mse: {h['last_train_noise_mse']:.6f}",
        "",
        "## Window Means",
        "",
        f"- first_{h['first_window_size']}_train_mean: {h['first_window_train_mean']:.6f}",
        f"- first_{h['first_window_size']}_val_mean: {h['first_window_val_mean']:.6f}",
        f"- last_{h['last_window_size']}_train_mean: {h['last_window_train_mean']:.6f}",
        f"- last_{h['last_window_size']}_val_mean: {h['last_window_val_mean']:.6f}",
        "",
        "## Artifact Checks",
        "",
        f"- complete_epoch_count: {checks['complete_epoch_count']}",
        f"- final_epoch_matches: {checks['final_epoch_matches']}",
        f"- has_best_checkpoint: {checks['has_best_checkpoint']}",
        f"- best_checkpoint_size_bytes: {checks['best_checkpoint_size_bytes']}",
        f"- has_latent_normalization: {checks['has_latent_normalization']}",
        f"- condition_channels_ok: {checks['condition_channels_ok']}",
        f"- latent_count_ok: {checks['latent_count_ok']}",
        f"- late_overfitting_flag: {checks['late_overfitting_flag']}",
        "",
        "## Dataset",
        "",
        f"- num_cases: {ds.get('num_cases')}",
        f"- latent_shape: `{ds.get('latent_shape')}`",
        f"- condition_shape: `{ds.get('condition_shape')}`",
        f"- condition_channel_names: `{ds.get('condition_channel_names')}`",
        f"- lesion_condition_mean: {float(ds.get('lesion_condition_mean', 0.0)):.6f}",
        f"- foreground_condition_mean: {float(ds.get('foreground_condition_mean', 0.0)):.6f}",
        "",
        "## Recommendation",
        "",
        f"- checkpoint_for_sampling: `{summary['recommendation']['checkpoint_for_sampling']}`",
        f"- reason: {summary['recommendation']['reason']}",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate Step 11 training artifacts.")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("code/step_11_anatomy_conditioned_latent_diffusion/outputs"),
    )
    parser.add_argument(
        "--dataset-summary",
        type=Path,
        default=Path(
            "code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset/anatomy_condition_dataset_summary.json"
        ),
    )
    parser.add_argument(
        "--validation-output-dir",
        type=Path,
        default=Path("code/step_11_anatomy_conditioned_latent_diffusion/outputs/validation"),
    )
    parser.add_argument("--expected-epochs", type=int, default=None)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--run-name", type=str, default="step11_training_validation")
    return parser


def main() -> None:
    args = make_parser().parse_args()
    run_dir = args.run_dir or resolve_latest_run(args.output_dir)
    validation_dir = args.validation_output_dir / f"{args.run_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    summary = validate_artifacts(run_dir, args.dataset_summary, args.expected_epochs, args.window)
    write_json(validation_dir / "step11_training_validation_summary.json", summary)
    write_csv(validation_dir / "step11_training_validation_metrics.csv", [summary["history_summary"]])
    write_report(validation_dir / "step11_training_validation_report.md", summary)
    print(f"[done] Step 11 validation report: {validation_dir}", flush=True)


if __name__ == "__main__":
    main()
