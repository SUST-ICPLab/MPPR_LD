"""Exploratory, read-only train-image support sensitivity; never selects a model.

Requires numpy, pandas, scipy and nibabel. Outputs aggregate metrics only.
Uses the frozen Step21 support implementation without modifying that protocol.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import nibabel as nib
import numpy as np
import pandas as pd

RELEASE = Path(__file__).resolve().parents[1]
SCRIPTS = RELEASE / "code/ultra/21_top_journal_validation/scripts"
sys.path.insert(0, str(SCRIPTS))
from morphology_topology_audit_v2 import frozen_anatomical_support

THRESHOLDS = (0.005, 0.01, 0.02, 0.05)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest().upper()


def load(root, value, expected_hash=None):
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    if expected_hash and sha(path) != expected_hash.upper():
        raise RuntimeError("Input hash mismatch; refusing analysis")
    image = nib.load(str(path))
    array = image.get_fdata(dtype=np.float32)
    if array.shape != (128, 128, 128) or not np.isfinite(array).all():
        raise RuntimeError("Input is not finite 128-cubed data")
    return array, image.affine


def check_geometry(a, b):
    if not np.allclose(a, b, rtol=0, atol=1e-5):
        raise RuntimeError("Image and mask geometry mismatch")


def run(root, out):
    if out.exists():
        raise RuntimeError("Output exists; use a new path to preserve previous evidence")
    base = root / "code/ultra"
    real_path = base / "21_top_journal_validation/evaluation/step21_internal_manifest/INTERNAL_TRAIN_VAL_MANIFEST.csv"
    synth_path = base / "20_generation_parameter_evaluation/evaluation/step20_new_synthetic_v1_audit/FINAL_DATASET_MANIFEST.csv"
    reference_path = base / "16c_multiscale_latent_diffusion/dataset/case_contract_audit.csv"
    real = pd.read_csv(real_path, dtype=str).fillna("")
    synthetic = pd.read_csv(synth_path, dtype=str).fillna("")
    reference = pd.read_csv(reference_path, dtype=str).fillna("")
    for frame in (real, reference):
        if not set(frame["split"]).issubset({"train", "val"}):
            raise RuntimeError("Test/unknown rows forbidden in input manifests")
    if not synthetic["source_split"].eq("train").all():
        raise RuntimeError("All synthetic sources must be train-only")
    if not synthetic["test_used"].str.lower().isin({"false", "0"}).all():
        raise RuntimeError("Synthetic manifest test isolation is not established")
    real = real[real["split"] == "train"].copy()
    reference = reference[reference["split"] == "train"].set_index("subject_id", verify_integrity=True)
    synthetic = synthetic[synthetic["branch"] == "lesion_conditioned"].copy()
    if len(real) != 56 or real.subject_id.nunique() != 56 or len(synthetic) != 112:
        raise RuntimeError("Expected 56 unique train sources and 112 conditioned images")
    if set(synthetic.source_subject_id) != set(real.subject_id) or set(reference.index) != set(real.subject_id):
        raise RuntimeError("Source/reference identity mismatch")
    if synthetic.sample_id.nunique() != 112:
        raise RuntimeError("Duplicate synthetic sample identities")
    if any(sorted(g.variant) != ["0", "1"] for _, g in synthetic.groupby("source_subject_id")):
        raise RuntimeError("Each source must have exactly variants 0 and 1")

    measurements = []
    max_reference_error = 0.0
    baseline_synthetic_errors = []
    source_generated_affine_mismatches = 0
    frozen_cases_path = base / "21_top_journal_validation/evaluation/step21_morphology_topology_step16c/MORPHOLOGY_CASE_METRICS.csv"
    frozen = pd.read_csv(frozen_cases_path, dtype=str)
    frozen = frozen[frozen.kind == "synthetic"].set_index("sample_id", verify_integrity=True)
    for index, row in enumerate(real.to_dict("records"), 1):
        source = row["subject_id"]
        ref = reference.loc[source]
        image, affine = load(root, row["image_path"], row["image_sha256"])
        lesion, mask_affine = load(root, row["mask_path"], ref["mask_sha256"])
        check_geometry(affine, mask_affine)
        if sha((root / row["image_path"]).resolve()) != ref["image_sha256"].upper():
            raise RuntimeError("Real image differs from frozen reference")
        lesion = lesion > 0
        supports = {t: frozen_anatomical_support(image, lesion, t) for t in THRESHOLDS}
        error = abs(supports[0.01].mean() - float(ref["support_fraction_128"]))
        max_reference_error = max(max_reference_error, error)
        if error > 1e-7:
            raise RuntimeError("Frozen real support failed to reproduce")
        for sample in synthetic[synthetic.source_subject_id == source].to_dict("records"):
            generated, generated_affine = load(root, sample["image_path"], sample["image_sha256"])
            annotation, annotation_affine = load(root, sample["annotation_path"], sample["annotation_sha256"])
            # Frozen exports use a different header convention from source arrays.
            # Record this explicitly; below, overlaps are voxel-index diagnostics
            # only, with identical conditioning masks, not physical-space claims.
            source_generated_affine_mismatches += int(not np.allclose(affine, generated_affine, rtol=0, atol=1e-5))
            check_geometry(generated_affine, annotation_affine)
            if not np.array_equal(annotation > 0, lesion):
                raise RuntimeError("Conditioning annotation differs from source lesion")
            for t in THRESHOLDS:
                support = frozen_anatomical_support(generated, lesion, t)
                reference_support = supports[t]
                if t == 0.01:
                    err = abs(support.mean() - float(frozen.loc[sample["sample_id"], "support_volume_fraction"]))
                    baseline_synthetic_errors.append(err)
                    if err > 1e-7:
                        raise RuntimeError("Frozen synthetic support failed to reproduce")
                measurements.append({
                    "source": source, "threshold": t,
                    "real_fraction": float(reference_support.mean()),
                    "synthetic_fraction": float(support.mean()),
                    "paired_delta": float(support.mean() - reference_support.mean()),
                    "source_support_dice": float(2 * (support & reference_support).sum() / (support.sum() + reference_support.sum())),
                    "extra_support_outside_source_fraction": float((support & ~reference_support).mean()),
                    "source_support_missed_fraction": float((reference_support & ~support).mean()),
                    "lesion_union_added_fraction": float((lesion & ~frozen_anatomical_support(generated, np.zeros_like(lesion), t)).mean()),
                })
        print(f"Audited train sources: {index}/56", flush=True)
    frame = pd.DataFrame(measurements)
    table = []
    for t, group in frame.groupby("threshold"):
        by_source = group.drop(columns="threshold").groupby("source").median()
        record = {"threshold_fraction": float(t)}
        record.update({f"{key}_source_median": float(value) for key, value in by_source.median().items()})
        record["sources_with_positive_delta"] = int((by_source.paired_delta > 0).sum())
        table.append(record)
    result = {
        "status": "COMPLETE_EXPLORATORY_SUPPORT_SENSITIVITY_NOT_A_MODEL_GATE",
        "analysis_unit": "56 source subjects; median of two variants per source before cohort median",
        "train_sources": 56, "generated_images": 112,
        "validation_images_read": 0, "test_images_read": 0,
        "thresholds_fixed_before_run": list(THRESHOLDS),
        "threshold_or_model_selected": False,
        "image_and_mask_hashes_checked": True,
        "image_and_mask_geometry_checked": True,
        "source_generated_affine_mismatches": source_generated_affine_mismatches,
        "overlap_space": "voxel-index only; source and generated mask arrays verified identical; cross-image affine agreement is NOT assumed",
        "real_reference_max_abs_error": max_reference_error,
        "synthetic_reference_max_abs_error": max(baseline_synthetic_errors),
        "input_manifest_sha256": {"real": sha(real_path), "synthetic": sha(synth_path), "reference": sha(reference_path), "frozen_case_metrics": sha(frozen_cases_path)},
        "script_sha256": sha(Path(__file__)),
        "frozen_support_implementation_sha256": sha(SCRIPTS / "morphology_topology_audit_v2.py"),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "nibabel": nib.__version__},
        "table": table,
        "claim_boundary": "Descriptive train-only sensitivity, not independent confirmation. Image-derived support is not a brain/tissue segmentation. Threshold changes are measurement probes, not image corrections. No frozen results are superseded.",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.asset_root.resolve(), args.out.resolve())
