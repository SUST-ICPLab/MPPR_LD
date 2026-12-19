#!/usr/bin/env python
"""Validate Step 12 training artifacts and summarize weighted diffusion loss."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def resolve_run_dir(args: argparse.Namespace) -> Path:
    if args.run_dir:
        if not args.run_dir.exists():
            raise FileNotFoundError(f"--run-dir does not exist: {args.run_dir}")
        return args.run_dir

    candidates: list[Path] = []
    latest_files = [
        args.step12_root / "latest_run.txt",
        args.step12_root / "outputs" / "latest_run.txt",
    ]
    for latest in latest_files:
        if latest.exists():
            text = latest.read_text(encoding="utf-8-sig").strip()
            if text:
                path = Path(text)
                candidates.append(path)
                candidates.append(args.project_root / path)
                candidates.append(args.step12_root / path.name)
                candidates.append(args.step12_root / "outputs" / path.name)

    candidates.extend(sorted(args.step12_root.glob("lesion_aware_ldm_*"), key=lambda p: p.stat().st_mtime, reverse=True))
    candidates.extend(sorted((args.step12_root / "outputs").glob("lesion_aware_ldm_*"), key=lambda p: p.stat().st_mtime, reverse=True) if (args.step12_root / "outputs").exists() else [])

    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if (candidate / "training_history.json").exists() and (candidate / "run_config.json").exists():
            return candidate
    raise FileNotFoundError("Could not resolve a Step 12 run directory. Pass --run-dir explicitly.")


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else math.nan


def summarize_history(history: list[dict[str, Any]], window: int) -> dict[str, Any]:
    if not history:
        raise RuntimeError("training_history.json contains no history rows.")
    train_key = "train_weighted_noise_mse"
    val_key = "val_weighted_noise_mse"
    best = min(history, key=lambda row: float(row[val_key]))
    last = history[-1]
    first = history[: min(window, len(history))]
    tail = history[-min(window, len(history)) :]
    return {
        "epoch_count": len(history),
        "best_epoch": int(best["epoch"]),
        "best_train_weighted_noise_mse": float(best[train_key]),
        "best_val_weighted_noise_mse": float(best[val_key]),
        "last_epoch": int(last["epoch"]),
        "last_train_weighted_noise_mse": float(last[train_key]),
        "last_val_weighted_noise_mse": float(last[val_key]),
        "first_window_size": len(first),
        "first_window_train_mean": mean([float(row[train_key]) for row in first]),
        "first_window_val_mean": mean([float(row[val_key]) for row in first]),
        "last_window_size": len(tail),
        "last_window_train_mean": mean([float(row[train_key]) for row in tail]),
        "last_window_val_mean": mean([float(row[val_key]) for row in tail]),
    }


def validate(args: argparse.Namespace) -> dict[str, Any]:
    run_dir = resolve_run_dir(args)
    run_config = read_json(run_dir / "run_config.json")
    history = read_json(run_dir / "training_history.json").get("history", [])
    h = summarize_history(history, args.window)
    best_checkpoint = run_dir / "checkpoints" / "best.pt"
    latent_norm = run_dir / "latent_normalization.pt"
    expected_epochs = args.expected_epochs or int(run_config.get("epochs", 0))
    late_overfit = h["last_window_val_mean"] > h["first_window_val_mean"] * args.overfit_ratio and h["last_window_train_mean"] < h["first_window_train_mean"]
    success = (
        h["epoch_count"] >= expected_epochs
        and h["last_epoch"] >= expected_epochs
        and best_checkpoint.exists()
        and best_checkpoint.stat().st_size > 0
        and latent_norm.exists()
        and tuple(run_config.get("condition_shape", [])) == (2, 16, 16, 16)
    )
    return {
        "validated_at": datetime.now().isoformat(timespec="seconds"),
        "status": "success_with_late_overfitting" if success and late_overfit else "success" if success else "failed",
        "success": success,
        "run_dir": run_dir,
        "best_checkpoint": best_checkpoint,
        "checks": {
            "expected_epochs": expected_epochs,
            "epoch_count_ok": h["epoch_count"] >= expected_epochs,
            "last_epoch_ok": h["last_epoch"] >= expected_epochs,
            "best_checkpoint_exists": best_checkpoint.exists(),
            "best_checkpoint_size_bytes": best_checkpoint.stat().st_size if best_checkpoint.exists() else 0,
            "latent_normalization_exists": latent_norm.exists(),
            "condition_shape_ok": tuple(run_config.get("condition_shape", [])) == (2, 16, 16, 16),
            "late_overfitting_flag": late_overfit,
        },
        "history_summary": h,
        "run_config_summary": {
            "conditioning": run_config.get("conditioning"),
            "epochs": run_config.get("epochs"),
            "batch_size": run_config.get("batch_size"),
            "learning_rate": run_config.get("learning_rate"),
            "lesion_condition_scale": run_config.get("lesion_condition_scale"),
            "foreground_condition_scale": run_config.get("foreground_condition_scale"),
            "lesion_loss_weight": run_config.get("lesion_loss_weight"),
            "foreground_loss_weight": run_config.get("foreground_loss_weight"),
            "train_count": run_config.get("train_count"),
            "val_count": run_config.get("val_count"),
        },
        "recommendation": "Use best.pt for sampling; do not use the final epoch." if late_overfit else "Use best.pt for sampling and QC.",
    }


def write_report(path: Path, summary: dict[str, Any]) -> None:
    h = summary["history_summary"]
    checks = summary["checks"]
    lines = [
        "# Step 12 Training Validation",
        "",
        f"- status: `{summary['status']}`",
        f"- run_dir: `{summary['run_dir']}`",
        f"- best_checkpoint: `{summary['best_checkpoint']}`",
        "",
        "## Metrics",
        "",
        f"- epoch_count: {h['epoch_count']}",
        f"- best_epoch: {h['best_epoch']}",
        f"- best_val_weighted_noise_mse: {h['best_val_weighted_noise_mse']:.6f}",
        f"- last_epoch: {h['last_epoch']}",
        f"- last_val_weighted_noise_mse: {h['last_val_weighted_noise_mse']:.6f}",
        f"- first_{h['first_window_size']}_val_mean: {h['first_window_val_mean']:.6f}",
        f"- last_{h['last_window_size']}_val_mean: {h['last_window_val_mean']:.6f}",
        "",
        "## Checks",
        "",
        *[f"- {key}: {value}" for key, value in checks.items()],
        "",
        "## Recommendation",
        "",
        summary["recommendation"],
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate Step 12 lesion-aware latent diffusion training.")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--step12-root", type=Path, default=Path("code/step_12_lesion_aware_latent_diffusion"))
    parser.add_argument("--output-dir", type=Path, default=Path("code/step_12_lesion_aware_latent_diffusion/validation"))
    parser.add_argument("--expected-epochs", type=int, default=600)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--overfit-ratio", type=float, default=1.5)
    return parser


def main() -> None:
    args = make_parser().parse_args()
    out_dir = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    summary = validate(args)
    write_json(out_dir / "step12_training_validation_summary.json", summary)
    write_report(out_dir / "step12_training_validation_report.md", summary)
    print(f"[done] Step 12 validation: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
