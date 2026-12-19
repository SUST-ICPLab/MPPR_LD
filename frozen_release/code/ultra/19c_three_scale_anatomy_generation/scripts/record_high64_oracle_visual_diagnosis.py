#!/usr/bin/env python3
"""Record the manual diagnosis of the High64 oracle/full-chain comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
EXPECTED_STATUS = "HIGH64_ORACLE_COMPARISON_READY_FOR_VISUAL_DIAGNOSIS"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def repo_path(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT).as_posix()


def record(args: argparse.Namespace) -> None:
    if args.output.exists() and not args.overwrite:
        raise RuntimeError("Oracle visual diagnosis already exists: %s" % args.output)
    reviewer = args.reviewer.strip()
    if not reviewer or reviewer.upper() in {"YOUR_REVIEWER_ID", "REVIEWER_ID", "TODO"}:
        raise ValueError("A real reviewer name or stable reviewer ID is required.")
    if len(args.note.strip()) < 80:
        raise ValueError("A substantive visual note is required.")
    summary = load_json(args.summary)
    full_gate = load_json(args.full_visual_gate)
    if summary.get("status") != EXPECTED_STATUS or summary.get("test_used") is not False:
        raise RuntimeError("Oracle comparison summary is stale or used test data.")
    if summary.get("quality_claim_authorized") is not False:
        raise RuntimeError("Oracle comparison over-authorized its evidence.")
    if full_gate.get("status") != "FAIL" or full_gate.get("test_used") is not False:
        raise RuntimeError("Full-chain visual FAIL gate is missing.")
    if summary.get("full_visual_gate_sha256") != sha256_file(args.full_visual_gate):
        raise RuntimeError("Oracle comparison is not bound to the current full visual gate.")
    panels = sorted(args.comparison_dir.glob("per_subject_*/*.png"))
    if len(panels) != 60:
        raise RuntimeError("Expected exactly 60 oracle/full-chain comparison panels, found %d." % len(panels))
    panel_manifest = {repo_path(path): sha256_file(path) for path in panels}
    value = {
        "gate": "step19c_high64_oracle_visual_diagnosis",
        "status": "FAIL_HIGH64_STOCHASTIC_STAGE",
        "manual_decision": True,
        "reviewer": reviewer,
        "note": args.note.strip(),
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "comparison_summary": repo_path(args.summary),
        "comparison_summary_sha256": sha256_file(args.summary),
        "comparison_metrics": repo_path(args.metrics),
        "comparison_metrics_sha256": sha256_file(args.metrics),
        "full_visual_gate": repo_path(args.full_visual_gate),
        "full_visual_gate_sha256": sha256_file(args.full_visual_gate),
        "panel_count": len(panels),
        "panel_manifest_sha256": panel_manifest,
        "oracle_true_low32_also_noisy": True,
        "high64_stochastic_stage_failed": True,
        "mid32_visual_failure_remains_unresolved": True,
        "quality_claim_authorized": False,
        "additional_epochs_authorized": False,
        "test_access_authorized": False,
        "test_used": False,
        "next_stage_authorized": "step19d_deterministic_paired_high_frequency_refiner",
        "interpretation": "High64 raises gradient energy above the real-AE reference while reducing support consistency; visual review identifies the added energy as noise rather than anatomical detail.",
    }
    args.output.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[done] Oracle visual diagnosis -> %s" % args.output, flush=True)


def parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parent.parent
    comparison = root / "evaluation/step19c_high64_oracle_diagnostic"
    result = argparse.ArgumentParser()
    result.add_argument("--reviewer", required=True)
    result.add_argument("--note", required=True)
    result.add_argument("--comparison-dir", type=Path, default=comparison)
    result.add_argument("--summary", type=Path, default=comparison / "oracle_comparison_summary.json")
    result.add_argument("--metrics", type=Path, default=comparison / "oracle_comparison_metrics.csv")
    result.add_argument("--full-visual-gate", type=Path, default=root / "evaluation/step19c_high64_two_seed_full_val_gate/HIGH64_FULL_VISUAL_GATE.json")
    result.add_argument("--output", type=Path, default=comparison / "HIGH64_ORACLE_VISUAL_DIAGNOSIS.json")
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    record(parser().parse_args())
