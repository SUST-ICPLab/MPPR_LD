#!/usr/bin/env python3
"""Audit dHCP/FeTA/BONBID and build the immutable Step19 manifest.

This script never edits source metadata. It resolves the known stale dHCP
paths from the actual directory layout and binds BONBID to the frozen Step18
56/10/16 subject split.
"""

from __future__ import annotations

import argparse
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np

from common import EXPECTED_BONBID_COUNTS, REPO_ROOT, read_csv, sha256_file, write_csv, write_json


DATASET_SPECS = {
    "BONBID_HIE": {
        "domain": "bonbid",
        "image_type": "ADC",
        "mask_semantics": "lesion_binary",
        "image_directory": "BONBID_HIE/images",
        "mask_directory": "BONBID_HIE/lesion_masks",
        "mask_suffix": "_lesion.nii.gz",
    },
    "dHCP": {
        "domain": "dhcp",
        "image_type": "T2w",
        "mask_semantics": "tissue_labels",
        "image_directory": "dHCP/images",
        "mask_directory": "dHCP/tissue_masks",
        "mask_suffix": "_tissue.nii.gz",
    },
    "FeTA": {
        "domain": "feta",
        "image_type": "T2w",
        "mask_semantics": "tissue_labels",
        "image_directory": "FeTA/images",
        "mask_directory": "FeTA/tissue_masks",
        "mask_suffix": "_tissue.nii.gz",
    },
}


def entity_id(dataset: str, subject_id: str) -> str:
    if dataset == "dHCP" and "_ses-" in subject_id:
        return subject_id.split("_ses-", 1)[0]
    return subject_id


def relative_path(path: Path) -> str:
    return str(path.resolve().relative_to(REPO_ROOT.resolve())).replace("\\", "/")


def assign_external_splits(rows: Sequence[Dict[str, str]], dataset: str, seed: int, val_fraction: float) -> Dict[str, str]:
    entities = sorted({entity_id(dataset, row["subject_id"].strip()) for row in rows})
    if len(entities) < 2:
        raise RuntimeError("External dataset needs at least two subject entities: %s" % dataset)
    ranked = sorted(entities, key=lambda item: hashlib.sha256(("%s|%s|%s" % (seed, dataset, item)).encode("utf-8")).hexdigest())
    val_count = max(1, min(len(ranked) - 1, int(round(len(ranked) * val_fraction))))
    val_entities = set(ranked[:val_count])
    return {item: "val" if item in val_entities else "train" for item in entities}


def nifti_audit(image_path: Path, mask_path: Path, hash_mode: str) -> Tuple[Dict[str, Any], Set[int]]:
    try:
        import nibabel as nib
    except ImportError as error:
        raise RuntimeError("audit_external_datasets.py requires nibabel: pip install nibabel") from error

    image = nib.load(str(image_path))
    mask = nib.load(str(mask_path))
    image_shape = tuple(int(value) for value in image.shape[:3])
    mask_shape = tuple(int(value) for value in mask.shape[:3])
    image_spacing = tuple(float(value) for value in image.header.get_zooms()[:3])
    mask_spacing = tuple(float(value) for value in mask.header.get_zooms()[:3])
    image_affine = np.asarray(image.affine, dtype=np.float64)
    mask_affine = np.asarray(mask.affine, dtype=np.float64)
    mask_values = np.asanyarray(mask.dataobj)
    unique_float = np.unique(mask_values[np.isfinite(mask_values)])
    rounded = np.rint(unique_float)
    labels_are_integer = bool(np.allclose(unique_float, rounded, atol=1e-5))
    labels = {int(value) for value in rounded.tolist()} if labels_are_integer else set()
    image_proxy = np.asanyarray(image.dataobj)
    finite_fraction = float(np.isfinite(image_proxy).mean())
    image_hash = sha256_file(image_path) if hash_mode == "full" else "NOT_COMPUTED"
    mask_hash = sha256_file(mask_path) if hash_mode == "full" else "NOT_COMPUTED"
    return {
        "image_shape": "x".join(str(value) for value in image_shape),
        "mask_shape": "x".join(str(value) for value in mask_shape),
        "image_spacing": "x".join("%.6g" % value for value in image_spacing),
        "mask_spacing": "x".join("%.6g" % value for value in mask_spacing),
        "orientation": "".join(value or "?" for value in nib.aff2axcodes(image_affine)),
        "shape_match": int(image_shape == mask_shape),
        "spacing_match": int(np.allclose(image_spacing, mask_spacing, atol=1e-5, rtol=0.0)),
        "affine_match": int(np.allclose(image_affine, mask_affine, atol=1e-4, rtol=0.0)),
        "target_shape_128": int(image_shape == (128, 128, 128)),
        "target_spacing_1mm": int(np.allclose(image_spacing, (1.0, 1.0, 1.0), atol=1e-4, rtol=0.0)),
        "finite_fraction": finite_fraction,
        "mask_integer_labels": int(labels_are_integer),
        "mask_unique_count": int(unique_float.size),
        "mask_min": float(unique_float.min()) if unique_float.size else None,
        "mask_max": float(unique_float.max()) if unique_float.size else None,
        "image_sha256": image_hash,
        "mask_sha256": mask_hash,
    }, labels


def run(args: argparse.Namespace) -> None:
    if not 0.01 <= args.external_val_fraction <= 0.40:
        raise ValueError("external-val-fraction must be in [0.01, 0.40]")
    data_root = args.data_root.resolve()
    split_rows = read_csv(args.bonbid_split_manifest)
    bonbid_split = {row["subject_id"].strip(): row["split"].strip().lower() for row in split_rows}
    split_counts = Counter(bonbid_split.values())
    if dict(split_counts) != EXPECTED_BONBID_COUNTS:
        raise RuntimeError("BONBID split is not the frozen 56/10/16 contract: %s" % dict(split_counts))

    metadata_by_dataset = {
        dataset: read_csv(data_root / dataset / "metadata.csv") for dataset in DATASET_SPECS
    }
    external_splits = {
        dataset: assign_external_splits(metadata_by_dataset[dataset], dataset, args.seed, args.external_val_fraction)
        for dataset in ("dHCP", "FeTA")
    }
    output_dir = args.output_dir / args.run_name
    if output_dir.exists() and not args.overwrite:
        raise RuntimeError("Audit run already exists: %s" % output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: List[Dict[str, Any]] = []
    audit_rows: List[Dict[str, Any]] = []
    errors: List[str] = []
    warnings: List[str] = []
    dataset_labels: Dict[str, Set[int]] = defaultdict(set)
    observed_entities: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))

    for dataset, spec in DATASET_SPECS.items():
        seen_subjects = set()
        for metadata_row in metadata_by_dataset[dataset]:
            subject_id = metadata_row.get("subject_id", "").strip()
            if not subject_id or subject_id in seen_subjects:
                errors.append("%s duplicate/blank subject_id: %s" % (dataset, subject_id))
                continue
            seen_subjects.add(subject_id)
            image_path = data_root / spec["image_directory"] / (subject_id + ".nii.gz")
            mask_path = data_root / spec["mask_directory"] / (subject_id + spec["mask_suffix"])
            if not image_path.exists() or not mask_path.exists():
                errors.append("%s missing file(s): %s" % (dataset, subject_id))
                continue
            entity = entity_id(dataset, subject_id)
            if dataset == "BONBID_HIE":
                if subject_id not in bonbid_split:
                    errors.append("BONBID subject absent from frozen split: %s" % subject_id)
                    continue
                split = bonbid_split[subject_id]
            else:
                split = external_splits[dataset][entity]
            observed_entities[dataset][split].add(entity)
            test_locked = dataset == "BONBID_HIE" and split == "test"
            try:
                file_audit, labels = nifti_audit(image_path, mask_path, args.hash_mode)
            except Exception as error:
                errors.append("%s/%s unreadable: %s" % (dataset, subject_id, error))
                continue
            dataset_labels[dataset].update(labels)
            if not file_audit["shape_match"] or not file_audit["spacing_match"] or not file_audit["affine_match"]:
                errors.append("%s/%s image-mask grid mismatch" % (dataset, subject_id))
            if not file_audit["target_shape_128"] or not file_audit["target_spacing_1mm"]:
                errors.append("%s/%s is not canonical 128^3/1mm" % (dataset, subject_id))
            if file_audit["finite_fraction"] != 1.0:
                errors.append("%s/%s contains NaN/Inf" % (dataset, subject_id))
            if not file_audit["mask_integer_labels"]:
                errors.append("%s/%s mask is not integer-valued" % (dataset, subject_id))
            if spec["mask_semantics"] == "lesion_binary" and not labels <= {0, 1}:
                errors.append("%s/%s lesion mask is not binary: %s" % (dataset, subject_id, sorted(labels)))
            stale_metadata_path = metadata_row.get("image_path", "").replace("\\", "/")
            path_corrected = int(stale_metadata_path != relative_path(image_path))
            manifest_rows.append(
                {
                    "dataset": dataset,
                    "domain": spec["domain"],
                    "subject_id": subject_id,
                    "entity_id": entity,
                    "split": split,
                    "image_path": relative_path(image_path),
                    "mask_path": relative_path(mask_path),
                    "image_type": spec["image_type"],
                    "mask_semantics": spec["mask_semantics"],
                    "age_available": 0,
                    "use_for_pretraining": int(dataset in ("dHCP", "FeTA") and split in ("train", "val")),
                    "use_for_finetune": int(dataset == "BONBID_HIE" and split in ("train", "val")),
                    "test_locked": int(test_locked),
                    "source_metadata_path_corrected": path_corrected,
                    "image_sha256": file_audit["image_sha256"],
                    "mask_sha256": file_audit["mask_sha256"],
                }
            )
            audit_rows.append({"dataset": dataset, "subject_id": subject_id, **file_audit})

    manifest_rows.sort(key=lambda row: (row["dataset"], row["entity_id"], row["subject_id"]))
    audit_rows.sort(key=lambda row: (row["dataset"], row["subject_id"]))

    expected_total = sum(len(rows) for rows in metadata_by_dataset.values())
    if len(manifest_rows) != expected_total:
        errors.append("manifest row count %s != metadata row count %s" % (len(manifest_rows), expected_total))
    bonbid_observed = Counter(row["split"] for row in manifest_rows if row["dataset"] == "BONBID_HIE")
    if dict(bonbid_observed) != EXPECTED_BONBID_COUNTS:
        errors.append("observed BONBID counts violate 56/10/16: %s" % dict(bonbid_observed))

    for dataset, by_split in observed_entities.items():
        split_names = sorted(by_split)
        for index, left in enumerate(split_names):
            for right in split_names[index + 1 :]:
                overlap = by_split[left] & by_split[right]
                if overlap:
                    errors.append("%s entity leakage %s/%s: %s" % (dataset, left, right, sorted(overlap)))

    duplicate_images: Dict[str, List[str]] = defaultdict(list)
    if args.hash_mode == "full":
        for row in manifest_rows:
            duplicate_images[row["image_sha256"]].append("%s/%s" % (row["dataset"], row["subject_id"]))
    duplicate_groups = {digest: values for digest, values in duplicate_images.items() if len(values) > 1}
    if duplicate_groups:
        errors.append("exact duplicate image hashes found; see duplicate_hashes.json")

    if any(row["age_available"] == 0 for row in manifest_rows):
        warnings.append("Age/gestational-age fields are absent; Step19 Phase A does not claim age control.")
    warnings.append("dHCP and FeTA label vocabularies are not assumed equivalent; training uses mask>0 binary support only.")
    warnings.append("External T2w data are never used as ADC intensity targets.")

    write_csv(output_dir / "canonical_manifest.csv", manifest_rows)
    write_csv(output_dir / "file_audit.csv", audit_rows)
    write_json(output_dir / "duplicate_hashes.json", duplicate_groups)
    write_json(
        output_dir / "mask_label_audit.json",
        {
            dataset: {
                "labels": sorted(labels),
                "label_count": len(labels),
                "training_mapping": "binary_support: label > 0",
                "cross_dataset_tissue_equivalence_assumed": False,
            }
            for dataset, labels in sorted(dataset_labels.items())
        },
    )
    write_json(
        output_dir / "dataset_contract.json",
        {
            "schema_version": "step19_external_anatomy_v1",
            "status": "PASS" if not errors else "FAIL",
            "run_name": args.run_name,
            "seed": args.seed,
            "hash_mode": args.hash_mode,
            "manifest_rows": len(manifest_rows),
            "dataset_counts": dict(Counter(row["dataset"] for row in manifest_rows)),
            "split_counts": {
                dataset: dict(Counter(row["split"] for row in manifest_rows if row["dataset"] == dataset))
                for dataset in DATASET_SPECS
            },
            "bonbid_frozen_split": EXPECTED_BONBID_COUNTS,
            "bonbid_test_rows": sum(row["test_locked"] for row in manifest_rows),
            "bonbid_test_use_for_pretraining": sum(row["test_locked"] and row["use_for_pretraining"] for row in manifest_rows),
            "bonbid_test_use_for_finetune": sum(row["test_locked"] and row["use_for_finetune"] for row in manifest_rows),
            "external_val_fraction": args.external_val_fraction,
            "canonical_grid_required": {"shape": [128, 128, 128], "spacing_mm": [1.0, 1.0, 1.0]},
            "label_contract": "dataset-specific integer labels -> common binary anatomical support (mask > 0)",
            "modality_contract": "external T2w anatomy pretraining; BONBID-train-only ADC fine-tuning",
            "age_condition_available": False,
            "errors": errors,
            "warnings": warnings,
            "manifest_sha256": sha256_file(output_dir / "canonical_manifest.csv"),
            "test_used": False,
        },
    )
    print("[audit] rows=%s status=%s" % (len(manifest_rows), "PASS" if not errors else "FAIL"), flush=True)
    print("[audit] contract=%s" % (output_dir / "dataset_contract.json"), flush=True)
    if errors:
        raise RuntimeError("Step19 dataset audit failed with %s error(s); inspect dataset_contract.json" % len(errors))


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Audit external anatomy data and build a frozen manifest.")
    result.add_argument("--run-name", default="step19_contract_v1")
    result.add_argument("--data-root", type=Path, default=REPO_ROOT / "data-new")
    result.add_argument(
        "--bonbid-split-manifest",
        type=Path,
        default=REPO_ROOT / "code/ultra/18_downstream_validation/datasets/step18_final/holdout/subject_split.csv",
    )
    result.add_argument("--output-dir", type=Path, default=REPO_ROOT / "code/ultra/19_external_anatomy_pretraining/audit")
    result.add_argument("--external-val-fraction", type=float, default=0.10)
    result.add_argument("--seed", type=int, default=20260728)
    result.add_argument("--hash-mode", choices=("full", "none"), default="full")
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    run(parser().parse_args())

