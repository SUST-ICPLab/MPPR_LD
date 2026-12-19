from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from common import relative_or_absolute, sha256_file, write_json


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Bind Step20 supplemental audits to the frozen Step16C generator.")
    parser.add_argument("--synthetic-manifest", type=Path, required=True)
    parser.add_argument("--step20-protocol", type=Path, required=True)
    parser.add_argument("--step1-promotion", type=Path, required=True)
    parser.add_argument("--step2-promotion", type=Path, required=True)
    parser.add_argument("--formal-protocol", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args()
    root = args.root or Path(__file__).resolve().parents[3]
    protocol, stage1, stage2, formal = map(read_json, (
        args.step20_protocol, args.step1_promotion, args.step2_promotion, args.formal_protocol
    ))
    rows = list(csv.DictReader(args.synthetic_manifest.open("r", encoding="utf-8", newline="")))
    if len(rows) != 224 or len({row["source_subject_id"] for row in rows}) != 56:
        raise RuntimeError("Step20 synthetic manifest must contain 224 rows from 56 sources")
    if any(str(row.get("test_used", "")).lower() in {"1", "true", "yes"} for row in rows):
        raise RuntimeError("Step20 manifest indicates test use")
    s1_seeds = sorted({int(row["stage1_training_seed"]) for row in rows})
    s2_seeds = sorted({int(row["stage2_training_seed"]) for row in rows})
    if s1_seeds != [20260724, 20260725] or s2_seeds != [20260727]:
        raise RuntimeError(f"unexpected Step16C generator seeds: stage1={s1_seeds}, stage2={s2_seeds}")
    if stage2.get("selected_training_seed") != 20260727:
        raise RuntimeError("Step16C Stage2 promotion does not select seed20260727")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / "STEP16C_EVALUATION_SCOPE.json", {
        "status": "PASS_STEP16C_GENERATOR_SCOPE_BOUND",
        "generator_under_evaluation": {
            "name": "Step16C Stage2",
            "stage1_training_seeds": s1_seeds,
            "stage2_selected_training_seed": 20260727,
            "stage1_checkpoints": stage1.get("checkpoint_sha256"),
            "stage2_checkpoint_sha256": stage2.get("selected_checkpoint_sha256"),
            "stage2_checkpoint": stage2.get("selected_checkpoint"),
            "sampling_candidate": protocol.get("selected_candidate"),
        },
        "decoder_used_for_step20_images": formal.get("autoencoder"),
        "synthetic_manifest": {
            "path": relative_or_absolute(args.synthetic_manifest, root),
            "sha256": sha256_file(args.synthetic_manifest),
            "rows": len(rows),
            "source_subjects": 56,
        },
        "evaluation_encoder": {
            "role": "frozen learned medical feature sensitivity analysis only",
            "not_generator": True,
            "checkpoint": "code/ultra/19b_external_anatomy_generation/integration/step19b_bonbid_autoencoder.pt",
        },
        "test_accessed": False,
        "claim_boundary": "All Step21 metrics evaluate Step16C generated images. The Step19B/Step14C encoder is an evaluator representation, not the generator under evaluation.",
    })
    print("PASS_STEP16C_GENERATOR_SCOPE_BOUND")


if __name__ == "__main__":
    main()
