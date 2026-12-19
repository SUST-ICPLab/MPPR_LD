from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import bool_value, load_volume, load_manifest, resolve_path, sha256_file, write_json


def main() -> None:
    ap = argparse.ArgumentParser(description="Numeric/condition audit for generated MRI manifest.")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--allow-source-split", default="train-only",
                    help="Allowed source split label; external evaluation should use external_holdout.")
    args = ap.parse_args()
    root = args.root or Path(__file__).resolve().parents[3]
    df = load_manifest(args.manifest)
    errors: list[str] = []
    rows: list[dict] = []
    for i, row in df.iterrows():
        image = resolve_path(row["image_path"], root)
        item = {"row": int(i), "sample_id": row.get("sample_id", str(i)), "image_path": str(image)}
        if not image.exists():
            item["status"] = "missing_image"; errors.append(f"missing image: {image}"); rows.append(item); continue
        try:
            x, affine = load_volume(image)
            item.update({"shape": list(x.shape), "finite": bool(np.isfinite(x).all()),
                         "min": float(np.min(x)), "max": float(np.max(x)),
                         "mean": float(np.mean(x)), "std": float(np.std(x)),
                         "nonzero_fraction": float(np.mean(np.abs(x) > 1e-8)),
                         "image_sha256": sha256_file(image)})
            if not item["finite"] or item["std"] <= 1e-8:
                errors.append(f"non-finite or constant image: {image}")
            ann_value = row.get("annotation_path", row.get("mask_path", ""))
            if ann_value:
                ann_path = resolve_path(ann_value, root)
                mask, _ = load_volume(ann_path)
                item["annotation_shape"] = list(mask.shape)
                item["annotation_nonzero"] = int(np.count_nonzero(mask > 0.5))
                lesion_state = str(row.get("lesion_state", ""))
                if lesion_state == "0" and item["annotation_nonzero"] != 0:
                    errors.append(f"lesion-null annotation is nonzero: {ann_path}")
                if lesion_state == "1" and item["annotation_nonzero"] == 0:
                    errors.append(f"lesion-conditioned annotation is empty: {ann_path}")
        except Exception as exc:
            item["status"] = "load_error"; errors.append(f"{image}: {exc}")
        rows.append(item)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out_dir / "GENERATED_NUMERIC_AUDIT.csv", index=False)
    payload = {
        "status": "PASS_NUMERIC_REQUIRES_VISUAL_REVIEW" if not errors else "NUMERIC_FAIL",
        "samples": int(len(df)), "errors": errors,
        "paired_metrics_authorized": False,
        "note": "This audit does not prove realism and does not use random-generation paired MAE/PSNR/SSIM.",
    }
    write_json(args.out_dir / "GENERATED_NUMERIC_AUDIT.json", payload)
    if errors:
        raise SystemExit("generated dataset numeric audit FAILED")
    print("PASS_NUMERIC_REQUIRES_VISUAL_REVIEW")


if __name__ == "__main__":
    main()

