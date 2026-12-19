from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import load_manifest, relative_or_absolute, resolve_path, sha256_file, write_json


def main() -> None:
    ap = argparse.ArgumentParser(description="Lock a new external ADC/HIE holdout manifest.")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--forbidden-manifest", type=Path, required=True,
                    help="Existing canonical manifest; subject IDs and file hashes may not overlap.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dataset-name", required=True)
    ap.add_argument("--site-column", default="site")
    ap.add_argument("--root", type=Path, default=None)
    args = ap.parse_args()
    root = args.root or Path(__file__).resolve().parents[3]
    source = load_manifest(args.manifest)
    forbidden = load_manifest(args.forbidden_manifest)
    errors: list[str] = []
    if "split" not in source.columns:
        errors.append("new manifest must contain split=external_holdout")
    if "dataset" in source.columns and (source["dataset"] == args.dataset_name).any():
        errors.append("dataset_name already appears in source manifest; use a new locked dataset label")
    if "image_type" in source.columns and not source["image_type"].str.upper().str.contains("ADC").all():
        errors.append("external holdout must be ADC for this protocol")
    if "site" not in source.columns and args.site_column not in source.columns:
        errors.append("new manifest must contain a site column")
    if "split" in source.columns and not (source["split"] == "external_holdout").all():
        errors.append("all rows must have split=external_holdout")
    overlap_ids = set(source["subject_id"]) & set(forbidden["subject_id"])
    if overlap_ids:
        errors.append(f"subject ID overlap with existing project: {sorted(overlap_ids)[:8]}")
    for col in ("image_sha256", "mask_sha256"):
        if col in source.columns and col in forbidden.columns:
            overlap = set(source[col]) & (set(forbidden[col]) - {""})
            if overlap:
                errors.append(f"{col} overlap with existing project: {len(overlap)} files")
    locked = source.copy()
    locked["dataset"] = args.dataset_name
    locked["split"] = "external_holdout"
    locked["test_locked"] = "1"
    locked["selection_locked"] = "1"
    locked["image_path"] = locked["image_path"].map(lambda p: relative_or_absolute(resolve_path(p, root), root))
    if "mask_path" in locked.columns:
        locked["mask_path"] = locked["mask_path"].map(lambda p: relative_or_absolute(resolve_path(p, root), root) if p else "")
    for col in ("image_sha256", "mask_sha256"):
        if col not in locked.columns:
            locked[col] = ""
    for idx, row in locked.iterrows():
        image = resolve_path(row["image_path"], root)
        if not image.exists():
            errors.append(f"missing image row {idx}: {image}")
            continue
        locked.at[idx, "image_sha256"] = sha256_file(image)
        mask = resolve_path(row["mask_path"], root) if row.get("mask_path", "") else None
        if mask and mask.exists():
            locked.at[idx, "mask_sha256"] = sha256_file(mask)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    locked_path = args.out_dir / "EXTERNAL_HOLDOUT_LOCKED_MANIFEST.csv"
    locked.to_csv(locked_path, index=False)
    payload = {
        "status": "PASS" if not errors else "FAIL",
        "dataset": args.dataset_name,
        "split": "external_holdout",
        "subjects": int(len(locked)),
        "sites": sorted(set(locked[args.site_column])) if args.site_column in locked.columns else [],
        "test_locked": True,
        "selection_locked": True,
        "errors": errors,
        "manifest": str(locked_path),
    }
    write_json(args.out_dir / "EXTERNAL_HOLDOUT_LOCK.json", payload)
    if errors:
        raise SystemExit("external holdout lock FAILED; see EXTERNAL_HOLDOUT_LOCK.json")
    print(f"PASS: locked {len(locked)} external holdout subjects")


if __name__ == "__main__":
    main()

