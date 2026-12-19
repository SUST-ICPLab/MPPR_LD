#!/usr/bin/env python3
"""Record the final human gate and publish the QC-passed Step20 manifest."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from step20_common import (
    STEP_ROOT,
    file_record,
    load_study_protocol,
    read_csv,
    read_json,
    require_hash,
    resolve_path,
    sha256_file,
    write_csv,
    write_json,
)


def record(args: argparse.Namespace) -> None:
    protocol, _ = load_study_protocol(args.protocol)
    sample_dir = resolve_path(protocol["registered_outputs"]["new_dataset_dir"])
    audit_dir = resolve_path(protocol["registered_outputs"]["new_dataset_audit_dir"])
    gate_path = resolve_path(protocol["registered_outputs"]["new_dataset_gate"])
    if args.sample_dir.resolve() != sample_dir or args.audit_dir.resolve() != audit_dir or args.output_path.resolve() != gate_path:
        raise RuntimeError("Dataset, audit or gate path differs from the registered protocol.")
    summary_path = audit_dir / "NEW_SYNTHETIC_AUDIT_SUMMARY.json"
    summary = read_json(summary_path)
    numeric_pass = summary.get("status") == "NUMERIC_PASS_REQUIRES_VISUAL_REVIEW" and summary.get("flags") == []
    if summary.get("test_used") is not False:
        raise RuntimeError("Step20 audit did not preserve test isolation.")
    montages = summary.get("montages") or []
    if len(montages) != 21:
        raise RuntimeError("Expected 21 exhaustive montage pages.")
    for item in montages:
        require_hash(resolve_path(item["path"]), item["sha256"], "Step20 final montage")
    review = {
        "all_21_montage_pages_reviewed": args.all_pages == "pass",
        "brain_contour_and_internal_anatomy": args.anatomy == "pass",
        "lesion_conditioning_and_annotation_alignment": args.lesion_alignment == "pass",
        "lesion_null_plausibility": args.null_fidelity == "pass",
        "systematic_artifact_check": args.artifacts == "pass",
    }
    pass_requested = args.decision == "PASS"
    if pass_requested and (not numeric_pass or not all(review.values())):
        raise RuntimeError("PASS requires numeric PASS and every visual-review item to pass.")
    if not args.reviewer.strip() or len(args.note.strip()) < 20:
        raise ValueError("A reviewer and a specific note of at least 20 characters are required.")

    manifest = read_csv(sample_dir / "dataset_manifest.csv")
    numeric_rows = {row["sample_id"]: row for row in read_csv(audit_dir / "numeric_sample_qc.csv")}
    final_rows = []
    for row in manifest:
        numeric = numeric_rows[row["sample_id"]]
        row = dict(row)
        row["numeric_qc_pass"] = int(numeric["numeric_qc_pass"])
        row["manual_gate_pass"] = int(pass_requested)
        row["qc_pass"] = int(pass_requested and int(numeric["numeric_qc_pass"]) == 1)
        row["status"] = "QC_PASS" if row["qc_pass"] == 1 else ("MANUAL_FAIL" if not pass_requested else "NUMERIC_FAIL")
        final_rows.append(row)
    if pass_requested and (len(final_rows) != 224 or not all(row["qc_pass"] == 1 for row in final_rows)):
        raise RuntimeError("A PASS gate requires exactly 224 QC-passed samples.")
    final_manifest_path = audit_dir / "FINAL_DATASET_MANIFEST.csv"
    final_qc_path = audit_dir / "FINAL_DATASET_QC.csv"
    write_csv(final_manifest_path, final_rows)
    write_csv(final_qc_path, [{
        "sample_id": row["sample_id"],
        "subject_id": row["subject_id"],
        "branch": row["branch"],
        "variant": row["variant"],
        "numeric_qc_pass": row["numeric_qc_pass"],
        "manual_gate_pass": row["manual_gate_pass"],
        "qc_pass": row["qc_pass"],
        "status": row["status"],
    } for row in final_rows])
    write_json(args.output_path, {
        "schema_version": protocol["schema_version"],
        "gate": "step20_new_synthetic_set",
        "status": args.decision,
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "reviewer": args.reviewer.strip(),
        "note": args.note.strip(),
        "numeric_pass": numeric_pass,
        "manual_review": review,
        "audit_summary": file_record(summary_path),
        "final_dataset_manifest": file_record(final_manifest_path),
        "final_dataset_qc": file_record(final_qc_path),
        "counts": {
            "lesion_conditioned": sum(row["branch"] == "lesion_conditioned" and row["qc_pass"] == 1 for row in final_rows),
            "lesion_null": sum(row["branch"] == "lesion_null" and row["qc_pass"] == 1 for row in final_rows),
            "total_qc_pass": sum(row["qc_pass"] == 1 for row in final_rows),
        },
        "lesion_annotation_semantics": "paired conditioning mask, not a model-predicted segmentation",
        "downstream_use_authorized": pass_requested,
        "step18_mainline_remains_frozen": True,
        "test_used": False,
    }, exclusive=True)
    (audit_dir / "FINAL_DATASET_STATUS.txt").write_text(
        "%s\nGATE_SHA256=%s\n" % (args.decision, sha256_file(args.output_path)), encoding="utf-8"
    )
    print("[done] new dataset gate: %s" % args.output_path, flush=True)
    print("[status] %s total_qc_pass=%d" % (args.decision, sum(row["qc_pass"] == 1 for row in final_rows)), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Record the final Step20 synthetic-dataset visual gate.")
    result.add_argument("--protocol", type=Path, default=STEP_ROOT / "protocol/STEP20_PARAMETER_STUDY.json")
    result.add_argument("--sample-dir", type=Path, default=STEP_ROOT / "outputs/step20_new_synthetic_v1")
    result.add_argument("--audit-dir", type=Path, default=STEP_ROOT / "evaluation/step20_new_synthetic_v1_audit")
    result.add_argument("--output-path", type=Path, default=STEP_ROOT / "evaluation/step20_new_synthetic_v1_audit/NEW_SYNTHETIC_SET_GATE.json")
    result.add_argument("--decision", choices=("PASS", "FAIL"), required=True)
    result.add_argument("--reviewer", required=True)
    result.add_argument("--note", required=True)
    result.add_argument("--all-pages", choices=("pass", "fail"), required=True)
    result.add_argument("--anatomy", choices=("pass", "fail"), required=True)
    result.add_argument("--lesion-alignment", choices=("pass", "fail"), required=True)
    result.add_argument("--null-fidelity", choices=("pass", "fail"), required=True)
    result.add_argument("--artifacts", choices=("pass", "fail"), required=True)
    return result


if __name__ == "__main__":
    record(parser().parse_args())
