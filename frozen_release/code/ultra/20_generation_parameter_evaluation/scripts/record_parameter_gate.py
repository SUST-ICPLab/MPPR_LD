#!/usr/bin/env python3
"""Record the human parameter-selection decision after exhaustive montage review."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from step20_common import (
    STEP_ROOT,
    candidate_by_id,
    file_record,
    load_study_protocol,
    read_csv,
    read_json,
    require_hash,
    resolve_path,
    write_json,
)


def record(args: argparse.Namespace) -> None:
    protocol, _ = load_study_protocol(args.protocol)
    study_dir = resolve_path(protocol["registered_outputs"]["study_dir"])
    gate_path = resolve_path(protocol["registered_outputs"]["parameter_gate"])
    if args.study_dir.resolve() != study_dir or args.output_path.resolve() != gate_path:
        raise RuntimeError("Study or gate path differs from the registered protocol.")
    summary_path = study_dir / "PARAMETER_STUDY_SUMMARY.json"
    receipt_path = study_dir / "RUN_RECEIPT.json"
    table_path = study_dir / "parameter_candidate_summary.csv"
    summary = read_json(summary_path)
    receipt = read_json(receipt_path)
    require_hash(summary_path, receipt["summary"]["sha256"], "parameter summary")
    require_hash(table_path, receipt["candidate_summary"]["sha256"], "parameter candidate table")
    if summary.get("status") != "NUMERIC_COMPLETE_REQUIRES_MANUAL_PARAMETER_SELECTION" or summary.get("test_used") is not False:
        raise RuntimeError("Parameter study is incomplete or used test data.")
    candidate = candidate_by_id(protocol, args.candidate_id)
    rows = {row["candidate_id"]: row for row in read_csv(table_path)}
    if args.candidate_id not in rows:
        raise RuntimeError("Selected candidate is absent from the evaluated table.")
    numeric_pass = int(rows[args.candidate_id]["numeric_pass"]) == 1
    review = {
        "all_candidate_montages_reviewed": args.all_candidates == "pass",
        "brain_contour_and_internal_anatomy": args.anatomy == "pass",
        "lesion_conditioned_local_fidelity": args.lesion_fidelity == "pass",
        "lesion_null_plausibility": args.null_fidelity == "pass",
        "systematic_artifact_check": args.artifacts == "pass",
    }
    pass_requested = args.decision == "PASS"
    if pass_requested and (not numeric_pass or not all(review.values())):
        raise RuntimeError("PASS requires numeric eligibility and every manual review item to pass.")
    if not args.reviewer.strip() or len(args.note.strip()) < 20:
        raise ValueError("A reviewer and a specific note of at least 20 characters are required.")
    montage_records = summary.get("montages") or []
    if len(montage_records) != len(protocol["parameter_candidates"]) * 3:
        raise RuntimeError("Not all candidate/plane montages are registered.")
    for item in montage_records:
        require_hash(resolve_path(item["path"]), item["sha256"], "parameter montage")

    write_json(args.output_path, {
        "schema_version": protocol["schema_version"],
        "gate": "step20_parameter_selection",
        "status": args.decision,
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "reviewer": args.reviewer.strip(),
        "note": args.note.strip(),
        "selected_candidate_id": args.candidate_id,
        "selected_parameters": candidate,
        "numeric_eligible": numeric_pass,
        "manual_review": review,
        "parameter_summary": file_record(summary_path),
        "candidate_table": file_record(table_path),
        "all_montages": montage_records,
        "selection_used_step18_test": False,
        "selection_used_downstream_metrics": False,
        "new_dataset_export_authorized": pass_requested,
        "test_used": False,
    }, exclusive=True)
    print("[done] parameter gate: %s" % args.output_path, flush=True)
    print("[status] %s candidate=%s" % (args.decision, args.candidate_id), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Record the Step20 manual parameter-selection gate.")
    result.add_argument("--protocol", type=Path, default=STEP_ROOT / "protocol/STEP20_PARAMETER_STUDY.json")
    result.add_argument("--study-dir", type=Path, default=STEP_ROOT / "evaluation/step20_parameter_study_v1")
    result.add_argument("--output-path", type=Path, default=STEP_ROOT / "evaluation/step20_parameter_study_v1/PARAMETER_SELECTION_GATE.json")
    result.add_argument("--decision", choices=("PASS", "FAIL"), required=True)
    result.add_argument("--candidate-id", required=True)
    result.add_argument("--reviewer", required=True)
    result.add_argument("--note", required=True)
    result.add_argument("--all-candidates", choices=("pass", "fail"), required=True)
    result.add_argument("--anatomy", choices=("pass", "fail"), required=True)
    result.add_argument("--lesion-fidelity", choices=("pass", "fail"), required=True)
    result.add_argument("--null-fidelity", choices=("pass", "fail"), required=True)
    result.add_argument("--artifacts", choices=("pass", "fail"), required=True)
    return result


if __name__ == "__main__":
    record(parser().parse_args())
