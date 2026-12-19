from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import relative_or_absolute, resolve_path, sha256_file, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Lock BONBID train+validation while physically excluding test.")
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--expected-train", type=int, default=56)
    parser.add_argument("--expected-val", type=int, default=10)
    args = parser.parse_args()
    root = args.root or Path(__file__).resolve().parents[3]
    metadata = pd.read_csv(args.metadata, dtype=str).fillna("")
    split = pd.read_csv(args.split_manifest, dtype=str).fillna("")
    if metadata["subject_id"].duplicated().any() or split["subject_id"].duplicated().any():
        raise RuntimeError("subject_id must be unique in metadata and split manifest")
    if not set(split["split"]).issubset({"train", "val", "test"}):
        raise RuntimeError("canonical split contains an unknown label")
    joined = split[["subject_id", "split"]].merge(
        metadata.drop(columns=["split"], errors="ignore"), on="subject_id", how="left", validate="one_to_one"
    )
    if joined["image_path"].eq("").any():
        missing = joined.loc[joined["image_path"].eq(""), "subject_id"].tolist()
        raise RuntimeError(f"metadata is missing split subjects: {missing}")
    selected = joined[joined["split"].isin(["train", "val"])].copy()
    counts = selected["split"].value_counts().to_dict()
    expected = {"train": args.expected_train, "val": args.expected_val}
    if counts != expected:
        raise RuntimeError(f"expected {expected}, got {counts}")
    rows = []
    for row in selected.sort_values(["split", "subject_id"]).to_dict("records"):
        image = resolve_path(row["image_path"], root)
        if not image.is_file():
            raise FileNotFoundError(image)
        rows.append({
            "dataset": row.get("dataset", "BONBID_HIE") or "BONBID_HIE",
            "domain": "bonbid_internal",
            "subject_id": row["subject_id"],
            "split": row["split"],
            "image_path": relative_or_absolute(image, root),
            "mask_path": row.get("mask_path", ""),
            "image_type": row.get("image_type", "ADC") or "ADC",
            "mask_semantics": "lesion_binary_conditioning_only",
            "test_locked": "1",
            "image_sha256": sha256_file(image),
        })
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = args.out_dir / "INTERNAL_TRAIN_VAL_MANIFEST.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    write_json(args.out_dir / "INTERNAL_TRAIN_VAL_LOCK.json", {
        "status": "PASS_INTERNAL_TRAIN_VAL_LOCKED_TEST_EXCLUDED",
        "counts": expected,
        "total": len(rows),
        "test_rows_written": 0,
        "source_split_manifest": relative_or_absolute(args.split_manifest, root),
        "manifest_sha256": sha256_file(output),
        "scope": "internal privacy/distribution sensitivity analysis only; not external generalization",
    })
    print("PASS_INTERNAL_TRAIN_VAL_LOCKED_TEST_EXCLUDED")


if __name__ == "__main__":
    main()
