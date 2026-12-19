"""Build separate reader and organizer packages without source-class hints.

The legacy prepare_reader_study.py exposes class prefixes and source paths.
This replacement is preparation only, not a completed expert evaluation.
"""
from __future__ import annotations

import argparse
import json
import secrets
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd


def prepare(real_manifest, synthetic_manifest, out_dir, root, n_real=30,
            n_synthetic=30, repeat_fraction=0.2, seed=None):
    if n_real < 1 or n_synthetic < 1 or not 0 <= repeat_fraction <= 1:
        raise ValueError("Positive sample counts and repeat fraction in [0, 1] required")
    if out_dir.exists():
        raise ValueError("Output must be a new directory")
    seed = secrets.randbits(64) if seed is None else seed
    rng = np.random.default_rng(seed)
    real = pd.read_csv(real_manifest, dtype=str).fillna("")
    syn = pd.read_csv(synthetic_manifest, dtype=str).fillna("")
    for frame in (real, syn):
        if not {"subject_id", "image_path"}.issubset(frame.columns):
            raise ValueError("Missing subject_id or image_path")
    if "split" not in real or not set(real.split).issubset({"val", "validation", "external_holdout"}):
        raise ValueError("Reader real input must contain only val/validation/external_holdout; locked test is forbidden")
    if real.subject_id.duplicated().any():
        raise ValueError("Real subjects must be unique")
    if "source_subject_id" not in syn or "source_split" not in syn:
        raise ValueError("Synthetic source identity and split are required")
    if not set(syn.source_split).issubset({"train", "val", "validation", "external_holdout"}):
        raise ValueError("Locked test or unknown synthetic source split is forbidden")
    if "test_used" in syn and not syn.test_used.str.lower().isin({"0", "false"}).all():
        raise ValueError("Synthetic input indicates test access")
    if "branch" not in syn:
        raise ValueError("Synthetic branch is required")
    syn = syn[syn.branch == "lesion_conditioned"].copy()
    if "qc_pass" in syn:
        syn = syn[syn.qc_pass.str.lower().isin({"1", "true"})].copy()
    if (real.image_path.eq("").any() or syn.image_path.eq("").any()
            or syn.source_subject_id.eq("").any()):
        raise ValueError("Empty image path or source identity")
    # One variant per source prevents sources with more variants dominating the study.
    selected_variants = [g.iloc[int(rng.integers(len(g)))] for _, g in syn.groupby("source_subject_id", sort=True)]
    syn = pd.DataFrame(selected_variants)
    if len(real) < n_real or len(syn) < n_synthetic:
        raise ValueError("Not enough unique real/synthetic sources")
    records = []
    for kind, frame, count in (("real", real, n_real), ("synthetic", syn, n_synthetic)):
        for i in rng.choice(len(frame), count, replace=False):
            row = frame.iloc[int(i)]
            path = Path(row.image_path)
            path = path if path.is_absolute() else root / path
            path = path.resolve(strict=True)
            records.append({"source_class": kind, "source_path": str(path),
                            "source_subject_id": str(row.subject_id if kind == "real" else row.source_subject_id),
                            "source_case_id": secrets.token_hex(12), "is_repeat": False})
    # Preflight all selected files before creating the reader package.
    for record in records:
        img = nib.load(record["source_path"])
        if len(img.shape) != 3 or not np.isfinite(img.affine).all():
            raise ValueError("Expected 3D images with finite geometry")
    originals = len(records)
    n_repeated = int(round(originals * repeat_fraction))
    for i in rng.choice(originals, n_repeated, replace=False):
        records.append({**records[int(i)], "is_repeat": True})
    rng.shuffle(records)
    reader = out_dir / "reader"
    private = out_dir / "organizer_private"
    (reader / "images").mkdir(parents=True)
    private.mkdir()
    public_rows, key = [], []
    for record in records:
        # Unrelated IDs for repeat presentations; all classes share the same prefix.
        case_id = "C" + secrets.token_hex(12)
        relative = f"images/{case_id}.nii.gz"
        original = nib.load(record["source_path"])
        data = original.get_fdata(dtype=np.float32)
        if not np.isfinite(data).all():
            raise ValueError("Non-finite input; discard incomplete reader package")
        # Fresh header drops descrip, aux_file, intent_name and extension metadata.
        clean = nib.Nifti1Image(data, original.affine)
        clean.set_data_dtype(np.float32)
        clean.header.set_xyzt_units(*original.header.get_xyzt_units())
        nib.save(clean, str(reader / relative))
        public_rows.append({"blinded_case_id": case_id, "image_path": relative})
        key.append({"blinded_case_id": case_id, **record})
    pd.DataFrame(public_rows).to_csv(reader / "READER_BLINDED_MANIFEST.csv", index=False)
    pd.DataFrame(key).to_csv(private / "READER_PRIVATE_KEY.csv", index=False)
    (private / "READER_PROTOCOL.json").write_text(json.dumps({
        "status": "PREPARATION_ONLY_NOT_EXPERT_VALIDATION", "version": 2,
        "seed_private": seed, "n_real_sources": n_real, "n_synthetic_sources": n_synthetic,
        "n_repeated_presentations": n_repeated, "locked_test_allowed": False,
        "reader_delivery": "Share only reader/, never organizer_private/ or the whole output directory.",
        "sampling": "QC-pass conditioned branch; one randomly selected variant per source; report selection policy",
        "limitations": "Header and path hints removed. Image/acquisition differences may still be recognizable. Randomization, display harmonization, endpoints, sample size and source-clustered analysis require a finalized study protocol. No experts have been recruited or scored by this script.",
    }, indent=2) + "\n", encoding="utf-8")
    return reader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-manifest", type=Path, required=True)
    parser.add_argument("--synthetic-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--n-real", type=int, default=30)
    parser.add_argument("--n-synthetic", type=int, default=30)
    parser.add_argument("--repeat-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    prepare(args.real_manifest, args.synthetic_manifest, args.out_dir, args.root,
            args.n_real, args.n_synthetic, args.repeat_fraction, args.seed)
    print("PREPARATION_ONLY: distribute only reader/; keep organizer_private/ separate")


if __name__ == "__main__":
    main()
