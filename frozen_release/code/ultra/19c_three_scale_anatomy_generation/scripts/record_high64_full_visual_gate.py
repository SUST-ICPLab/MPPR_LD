#!/usr/bin/env python3
"""Record the manual visual decision for Step19C full High64 validation."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
NUMERIC_PASS = "NUMERIC_PASS_REQUIRES_HIGH64_FULL_VISUAL_REVIEW"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def repo_path(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT).as_posix()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def record(args: argparse.Namespace) -> None:
    if args.output.exists() and not args.overwrite:
        raise RuntimeError("High64 full visual gate already exists: %s" % args.output)
    decision = args.decision.upper()
    if decision not in {"PASS", "FAIL"}:
        raise ValueError("decision must be PASS or FAIL.")
    reviewer = args.reviewer.strip()
    if not reviewer or reviewer.upper() in {"YOUR_REVIEWER_ID", "REVIEWER_ID", "YOUR_NAME", "TODO"}:
        raise ValueError("A real reviewer name or stable reviewer ID is required.")
    if len(args.note.strip()) < 80:
        raise ValueError("A substantive visual note of at least 80 characters is required.")

    audit = load_json(args.audit_summary)
    sampling = load_json(args.sampling_summary)
    if audit.get("status") != NUMERIC_PASS or audit.get("flags") != []:
        raise RuntimeError("High64 full numeric audit is not PASS.")
    if audit.get("quality_claim_authorized") is not False or audit.get("test_used") is not False:
        raise RuntimeError("Numeric audit overstepped the visual/test boundary.")
    if sampling.get("sample_payload_sha256") != sha256_file(args.sample_payload):
        raise RuntimeError("Full validation sample payload differs from its receipt.")
    if audit.get("sample_payload_sha256") != sha256_file(args.sample_payload):
        raise RuntimeError("Numeric audit is not bound to the current sample payload.")
    montage_paths = {
        "sagittal": args.montage_sagittal,
        "coronal": args.montage_coronal,
        "axial": args.montage_axial,
    }
    montage_hashes = {name: sha256_file(path) for name, path in montage_paths.items()}
    if audit.get("montage_sha256") != montage_hashes:
        raise RuntimeError("High64 montage hashes differ from the numeric audit.")

    write_json(args.output, {
        "gate": "step19c_high64_full_validation_visual",
        "status": decision,
        "manual_decision": True,
        "reviewer": reviewer,
        "note": args.note.strip(),
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "audit_summary": repo_path(args.audit_summary),
        "audit_summary_sha256": sha256_file(args.audit_summary),
        "audit_status": audit.get("status"),
        "sample_payload": repo_path(args.sample_payload),
        "sample_payload_sha256": sha256_file(args.sample_payload),
        "montage_sha256": montage_hashes,
        "quality_claim_authorized": decision == "PASS",
        "oracle_diagnostic_authorized": decision == "FAIL",
        "test_access_authorized": False,
        "test_used": False,
        "next_step": "oracle_true_low32_high64_diagnostic" if decision == "FAIL" else "freeze_step19c_validation_result",
        "interpretation": "FAIL records excessive random/anatomical divergence in the decoded full chain despite numeric tensor checks passing.",
    })
    print("[done] High64 full visual gate %s -> %s" % (decision, args.output), flush=True)


def parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parent.parent
    evaluation = root / "evaluation/step19c_high64_two_seed_full_val_gate"
    samples = root / "samples/step19c_high64_two_seed_full_val_ddim100_g1p0"
    result = argparse.ArgumentParser()
    result.add_argument("--decision", required=True)
    result.add_argument("--reviewer", required=True)
    result.add_argument("--note", required=True)
    result.add_argument("--audit-summary", type=Path, default=evaluation / "high64_full_audit_summary.json")
    result.add_argument("--sampling-summary", type=Path, default=samples / "sampling_summary.json")
    result.add_argument("--sample-payload", type=Path, default=samples / "high64_full_validation_samples.pt")
    result.add_argument("--montage-sagittal", type=Path, default=evaluation / "high64_full_sagittal.png")
    result.add_argument("--montage-coronal", type=Path, default=evaluation / "high64_full_coronal.png")
    result.add_argument("--montage-axial", type=Path, default=evaluation / "high64_full_axial.png")
    result.add_argument("--output", type=Path, default=evaluation / "HIGH64_FULL_VISUAL_GATE.json")
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    record(parser().parse_args())
