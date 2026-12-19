from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Record the corrected Step16C scope for morphology v2 outputs.")
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads((args.source_dir / "MORPHOLOGY_TOPOLOGY_AUDIT.json").read_text(encoding="utf-8"))
    if source.get("real_support_contract_recompute_max_abs", 1.0) > 1e-7:
        raise RuntimeError("source morphology audit did not pass frozen support recomputation")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("MORPHOLOGY_CASE_METRICS.csv", "MORPHOLOGY_COMPARISON.csv"):
        (args.out_dir / name).write_bytes((args.source_dir / name).read_bytes())
    source.update({
        "status": "PASS_STEP16C_SUPPORT_AUDIT_REQUIRES_ANATOMICAL_INTERPRETATION",
        "generator_under_evaluation": "Step16C Stage2",
        "support_definition": "Step16C frozen processed_image_anatomical_support_hist4096_v1; topology and shape on largest 26-connected component",
        "supersedes": "step21_morphology_topology (invalid obsolete >-0.95 support rule)",
        "claim_boundary": "All morphology metrics evaluate Step16C generated images. The support mask is a frozen conditioning/evaluation support rule, not a model-predicted segmentation.",
    })
    write_json(args.out_dir / "MORPHOLOGY_TOPOLOGY_AUDIT.json", source)
    print("PASS_STEP16C_SUPPORT_AUDIT_REQUIRES_ANATOMICAL_INTERPRETATION")


if __name__ == "__main__":
    main()
