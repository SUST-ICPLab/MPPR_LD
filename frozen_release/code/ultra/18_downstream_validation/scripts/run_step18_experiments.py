#!/usr/bin/env python
"""Run matched Step18 groups and seeds, then aggregate their metrics."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[4]


def csv_values(text: str) -> list[str]:
    return [value.strip() for value in text.split(",") if value.strip()]


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def validate_experiment_contract(manifests: dict[str, Path], reference_group: str) -> dict[str, object]:
    if reference_group not in manifests:
        raise ValueError(f"Reference group is missing: {reference_group}")
    rows_by_group = {group: read_manifest(path) for group, path in manifests.items()}
    reference_heldout = {
        (row["subject_id"], row["split"], row["image_path"], row["mask_path"])
        for row in rows_by_group[reference_group]
        if row["split"] in {"val", "test"}
    }
    synthetic_counts = {}
    errors = []
    for group, rows in rows_by_group.items():
        heldout = {
            (row["subject_id"], row["split"], row["image_path"], row["mask_path"])
            for row in rows
            if row["split"] in {"val", "test"}
        }
        if heldout != reference_heldout:
            errors.append(f"{group}: val/test rows differ from {reference_group}")
        leaked_synthetic = [row["sample_id"] for row in rows if row["split"] in {"val", "test"} and row.get("is_synthetic") == "1"]
        if leaked_synthetic:
            errors.append(f"{group}: synthetic rows found in val/test: {leaked_synthetic[:3]}")
        synthetic_counts[group] = sum(row["split"] == "train" and row.get("is_synthetic") == "1" for row in rows)
    primary_augmented = [group for group in ("traditional", "copy_paste", "step13") if group in synthetic_counts]
    primary_counts = {synthetic_counts[group] for group in primary_augmented}
    if len(primary_counts) > 1:
        errors.append(f"Primary augmented groups have unequal synthetic counts: {synthetic_counts}")
    contract = {
        "passed": not errors,
        "reference_group": reference_group,
        "heldout_rows": len(reference_heldout),
        "synthetic_train_counts": synthetic_counts,
        "errors": errors,
    }
    if errors:
        raise RuntimeError("Step18 experiment contract failed: " + "; ".join(errors))
    return contract


def run(args: argparse.Namespace) -> None:
    index_path = args.manifest_dir / "manifest_index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Manifest index not found: {index_path}")
    manifest_index = json.loads(index_path.read_text(encoding="utf-8"))
    leakage_path = args.manifest_dir / "leakage_report.json"
    if not leakage_path.exists() or not json.loads(leakage_path.read_text(encoding="utf-8")).get("passed"):
        raise RuntimeError(f"Leakage audit is missing or failed: {leakage_path}")
    requested_groups = csv_values(args.groups)
    missing = [group for group in requested_groups if group not in manifest_index]
    if missing:
        raise ValueError(f"Requested groups have no manifests: {missing}. Available: {sorted(manifest_index)}")
    seeds = [int(value) for value in csv_values(args.seeds)]
    if not seeds:
        raise ValueError("At least one seed is required.")

    manifests: dict[str, Path] = {}
    for group in requested_groups:
        manifest = Path(manifest_index[group]["path"])
        manifests[group] = manifest if manifest.is_absolute() else PROJECT_ROOT / manifest
    contract = validate_experiment_contract(manifests, args.reference_group)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "experiment_contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    for group in requested_groups:
        manifest = manifests[group]
        for seed in seeds:
            output_dir = args.output_dir / group / f"seed_{seed}"
            if args.resume and (output_dir / "evaluation_summary.json").exists():
                print(f"[skip] completed: {group} seed={seed}", flush=True)
                continue
            command = [
                sys.executable,
                str(SCRIPT_DIR / "train_lesion_segmentation.py"),
                "--manifest",
                str(manifest),
                "--group",
                group,
                "--output-dir",
                str(output_dir),
                "--epochs",
                str(args.epochs),
                "--patience",
                str(args.patience),
                "--batch-size",
                str(args.batch_size),
                "--base-channels",
                str(args.base_channels),
                "--steps-per-epoch",
                str(args.steps_per_epoch),
                "--learning-rate",
                str(args.learning_rate),
                "--num-workers",
                str(args.num_workers),
                "--cache-size",
                str(args.cache_size),
                "--seed",
                str(seed),
                "--device",
                args.device,
            ]
            if not args.amp:
                command.append("--no-amp")
            if args.online_augmentation:
                command.append("--online-augmentation")
            print(f"[run] group={group} seed={seed}", flush=True)
            subprocess.run(command, check=True)

    summary_dir = args.summary_dir or args.output_dir.parent.parent / "evaluation" / args.output_dir.name
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT_DIR / "summarize_step18.py"),
            "--run-root",
            str(args.output_dir),
            "--output-dir",
            str(summary_dir),
            "--reference-group",
            args.reference_group,
        ],
        check=True,
    )


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Run matched Step18 groups and random seeds.")
    result.add_argument("--manifest-dir", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--summary-dir", type=Path, default=None)
    result.add_argument("--groups", type=str, default="real_only,traditional,copy_paste,step13")
    result.add_argument("--seeds", type=str, default="20260718,20260719,20260720")
    result.add_argument("--reference-group", type=str, default="real_only")
    result.add_argument("--epochs", type=int, default=200)
    result.add_argument("--patience", type=int, default=30)
    result.add_argument("--batch-size", type=int, default=1)
    result.add_argument("--base-channels", type=int, default=8)
    result.add_argument("--steps-per-epoch", type=int, default=64)
    result.add_argument("--learning-rate", type=float, default=2e-4)
    result.add_argument("--num-workers", type=int, default=0)
    result.add_argument("--cache-size", type=int, default=8)
    result.add_argument("--device", type=str, default="cuda")
    result.add_argument("--amp", action="store_true", default=True)
    result.add_argument("--no-amp", dest="amp", action="store_false")
    result.add_argument("--online-augmentation", action="store_true", default=False)
    result.add_argument("--resume", action="store_true")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
