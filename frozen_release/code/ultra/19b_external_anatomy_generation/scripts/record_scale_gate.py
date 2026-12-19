#!/usr/bin/env python3
"""Record the provenance-bound manual low16/low32 scale decision."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from common import (
    EXPECTED_AUTOENCODER_IMPLEMENTATION_SHA256,
    EXPECTED_FROZEN_AUTOENCODER_SHA256,
    EXPECTED_FROZEN_LATENT_SHA256,
    sha256_file,
    torch_load_compatible,
    validate_metadata,
    write_json,
)


MONTAGE_NAMES = ("sagittal", "coronal", "axial")


def load_json(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError("Expected a JSON object: %s" % path)
    return payload


def main(args: argparse.Namespace) -> None:
    required_files = [
        args.dataset,
        args.scale_audit_summary,
        args.scale_metrics,
        args.montage_sagittal,
        args.montage_coronal,
        args.montage_axial,
        args.support_visual_gate,
        args.numeric_audit,
        args.autoencoder_checkpoint,
        args.autoencoder_implementation,
        args.latent_path,
    ]
    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(path)
    if args.output.exists() and not args.overwrite:
        raise RuntimeError(
            "Scale gate already exists: %s. Use --overwrite only to correct a documented mistake."
            % args.output
        )
    if not args.reviewer.strip():
        raise ValueError("Reviewer must be non-empty.")
    if len(args.note.strip()) < 20:
        raise ValueError("A substantive scale-review note (at least 20 characters) is required.")
    if args.decision == "PASS" and args.selected_low_size not in {16, 32}:
        raise ValueError("A PASS decision must explicitly select low size 16 or 32.")
    if args.decision == "FAIL" and args.selected_low_size is not None:
        raise ValueError("A FAIL decision must not select a deployment scale.")

    dataset_sha256 = sha256_file(args.dataset)
    numeric_sha256 = sha256_file(args.numeric_audit)
    support_gate_sha256 = sha256_file(args.support_visual_gate)
    autoencoder_sha256 = sha256_file(args.autoencoder_checkpoint)
    implementation_sha256 = sha256_file(args.autoencoder_implementation)
    latent_sha256 = sha256_file(args.latent_path)

    if autoencoder_sha256 != EXPECTED_FROZEN_AUTOENCODER_SHA256:
        raise RuntimeError("Frozen Autoencoder SHA256 mismatch.")
    if implementation_sha256 != EXPECTED_AUTOENCODER_IMPLEMENTATION_SHA256:
        raise RuntimeError("Frozen Autoencoder implementation SHA256 mismatch.")
    if latent_sha256 != EXPECTED_FROZEN_LATENT_SHA256:
        raise RuntimeError("Frozen latent SHA256 mismatch.")

    numeric = load_json(args.numeric_audit)
    support_gate = load_json(args.support_visual_gate)
    scale = load_json(args.scale_audit_summary)
    if numeric.get("status") != "NUMERIC_PASS_REQUIRES_VISUAL_REVIEW":
        raise RuntimeError("Numeric dataset audit is not PASS.")
    if numeric.get("dataset_sha256") != dataset_sha256:
        raise RuntimeError("Numeric audit belongs to a different dataset.")
    if support_gate.get("gate") != "support_visual" or support_gate.get("status") != "PASS":
        raise RuntimeError("An immutable PASS support_visual gate is required.")
    if support_gate.get("dataset_sha256") != dataset_sha256:
        raise RuntimeError("Support gate belongs to a different dataset.")
    if support_gate.get("numeric_audit_sha256") != numeric_sha256:
        raise RuntimeError("Support gate is not bound to this numeric audit.")
    if scale.get("status") != "READY_REQUIRES_SCALE16_VISUAL_DECISION":
        raise RuntimeError("Deterministic scale audit is incomplete.")
    if scale.get("dataset_sha256") != dataset_sha256:
        raise RuntimeError("Scale audit belongs to a different dataset.")
    if scale.get("numeric_audit_sha256") != numeric_sha256:
        raise RuntimeError("Scale audit is not bound to this numeric audit.")
    if scale.get("support_visual_gate_sha256") != support_gate_sha256:
        raise RuntimeError("Scale audit is not bound to this support gate.")
    if scale.get("autoencoder_sha256") != autoencoder_sha256:
        raise RuntimeError("Scale audit used a different Autoencoder checkpoint.")
    if scale.get("autoencoder_implementation_sha256") != implementation_sha256:
        raise RuntimeError("Scale audit used a different decoder implementation.")
    if scale.get("latent_sha256") != latent_sha256:
        raise RuntimeError("Scale audit used a different latent payload.")
    if scale.get("split_used") != "train_only" or int(scale.get("num_cases", -1)) != 6:
        raise RuntimeError("Formal scale decision requires the preregistered six train-only cases.")

    if scale.get("metrics_sha256") != sha256_file(args.scale_metrics):
        raise RuntimeError("Scale metrics changed after the scale audit.")
    montage_paths = {
        "sagittal": args.montage_sagittal,
        "coronal": args.montage_coronal,
        "axial": args.montage_axial,
    }
    observed_montage_hashes = {name: sha256_file(path) for name, path in montage_paths.items()}
    if scale.get("montage_sha256") != observed_montage_hashes:
        raise RuntimeError("At least one scale montage changed after the audit.")

    dataset = torch_load_compatible(args.dataset, "cpu")
    metadata = dataset.get("metadata") or []
    split_indices = validate_metadata(metadata, {"train": 56, "val": 10})
    train_subjects = {str(metadata[index]["subject_id"]) for index in split_indices["train"]}
    scale_subjects = [str(value) for value in scale.get("subjects", [])]
    if len(scale_subjects) != 6 or len(set(scale_subjects)) != 6 or not set(scale_subjects) <= train_subjects:
        raise RuntimeError("Scale audit subject list is not six unique train cases.")
    with args.scale_metrics.open("r", encoding="utf-8-sig", newline="") as handle:
        metric_rows = list(csv.DictReader(handle))
    if (
        len(metric_rows) != 6
        or [str(row.get("subject_id", "")) for row in metric_rows] != scale_subjects
        or any(str(row.get("split", "")).lower() != "train" for row in metric_rows)
    ):
        raise RuntimeError("Scale metrics do not match the six train-only audited subjects.")

    payload = {
        "gate": "decomposition_scale_visual",
        "status": args.decision,
        "selected_low_size": args.selected_low_size,
        "reviewer": args.reviewer.strip(),
        "note": args.note.strip(),
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "manual_decision": True,
        "dataset": str(args.dataset).replace("\\", "/"),
        "dataset_sha256": dataset_sha256,
        "scale_audit_summary": str(args.scale_audit_summary).replace("\\", "/"),
        "scale_audit_summary_sha256": sha256_file(args.scale_audit_summary),
        "scale_metrics": str(args.scale_metrics).replace("\\", "/"),
        "scale_metrics_sha256": sha256_file(args.scale_metrics),
        "montage_sha256": observed_montage_hashes,
        "numeric_audit_sha256": numeric_sha256,
        "support_visual_gate_sha256": support_gate_sha256,
        "autoencoder_sha256": autoencoder_sha256,
        "autoencoder_implementation_sha256": implementation_sha256,
        "latent_sha256": latent_sha256,
        "subjects": scale_subjects,
        "interpretation": (
            "PASS freezes the selected deterministic low-frequency scale before any diffusion result is observed; "
            "FAIL forbids Stage 1 training."
        ),
    }
    write_json(args.output, payload)
    print(
        "[done] decomposition scale visual gate: %s selected=%s -> %s"
        % (args.decision, args.selected_low_size, args.output),
        flush=True,
    )


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Record the immutable Step19B low16/low32 visual decision.")
    result.add_argument("--decision", choices=("PASS", "FAIL"), required=True)
    result.add_argument("--selected-low-size", type=int, choices=(16, 32))
    result.add_argument("--dataset", type=Path, required=True)
    result.add_argument("--scale-audit-summary", type=Path, required=True)
    result.add_argument("--scale-metrics", type=Path, required=True)
    result.add_argument("--montage-sagittal", type=Path, required=True)
    result.add_argument("--montage-coronal", type=Path, required=True)
    result.add_argument("--montage-axial", type=Path, required=True)
    result.add_argument("--support-visual-gate", type=Path, required=True)
    result.add_argument("--numeric-audit", type=Path, required=True)
    result.add_argument("--autoencoder-checkpoint", type=Path, required=True)
    result.add_argument("--autoencoder-implementation", type=Path, required=True)
    result.add_argument("--latent-path", type=Path, required=True)
    result.add_argument("--reviewer", required=True)
    result.add_argument("--note", required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    main(parser().parse_args())
