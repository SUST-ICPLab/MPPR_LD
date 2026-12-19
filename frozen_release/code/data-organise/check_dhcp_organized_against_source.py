#!/usr/bin/env python
"""Read-only validation for organized dHCP files against the F: source."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from organize_dhcp_f_to_e_safe import discover_cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate E: organized dHCP against F: source files.")
    parser.add_argument("--source-root", type=Path, default=Path("F:/dhcp"))
    parser.add_argument("--out-root", type=Path, default=Path("E:/organized_data"))
    parser.add_argument("--report", type=Path, default=Path("reports/dhcp_organized_validation.csv"))
    args = parser.parse_args()

    cases = discover_cases(args.source_root)
    rows: list[dict[str, str]] = []
    ok = 0
    bad = 0
    for case in cases:
        dst_img = args.out_root / "dHCP" / "images" / f"dHCP_{case.subject_id}.nii.gz"
        dst_mask = None if case.mask is None else args.out_root / "dHCP" / "tissue_masks" / f"dHCP_{case.subject_id}_tissue.nii.gz"
        image_ok = dst_img.exists() and dst_img.stat().st_size == case.image.stat().st_size
        mask_ok = case.mask is None or (dst_mask is not None and dst_mask.exists() and dst_mask.stat().st_size == case.mask.stat().st_size)
        plausible_source = case.image.stat().st_size > 1_000_000 and (case.mask is None or case.mask.stat().st_size > 10_000)
        plausible_output = dst_img.exists() and dst_img.stat().st_size > 1_000_000 and (
            dst_mask is None or (dst_mask.exists() and dst_mask.stat().st_size > 10_000)
        )
        status = "OK" if image_ok and mask_ok and plausible_source and plausible_output else "BAD"
        ok += status == "OK"
        bad += status == "BAD"
        rows.append(
            {
                "subject_id": case.subject_id,
                "status": status,
                "source_image_size": str(case.image.stat().st_size),
                "organized_image_size": "" if not dst_img.exists() else str(dst_img.stat().st_size),
                "source_mask_size": "" if case.mask is None else str(case.mask.stat().st_size),
                "organized_mask_size": "" if dst_mask is None or not dst_mask.exists() else str(dst_mask.stat().st_size),
                "plausible_source": str(plausible_source),
                "plausible_output": str(plausible_output),
                "source_image": str(case.image).replace("\\", "/"),
                "source_mask": "" if case.mask is None else str(case.mask).replace("\\", "/"),
                "organized_image": str(dst_img).replace("\\", "/"),
                "organized_mask": "" if dst_mask is None else str(dst_mask).replace("\\", "/"),
            }
        )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["subject_id", "status"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[source cases] {len(cases)}")
    print(f"[valid organized cases] {ok}")
    print(f"[bad or missing cases] {bad}")
    print(f"[report] {args.report}")


if __name__ == "__main__":
    main()
