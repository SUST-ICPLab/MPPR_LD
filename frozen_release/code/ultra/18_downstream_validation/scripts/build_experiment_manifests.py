#!/usr/bin/env python
"""Build leakage-audited Step 18 lesion-segmentation manifests."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[4]
STEP_DIR = Path(__file__).resolve().parents[1]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def resolve_project_path(path_text: str, fallback_dirs: Iterable[Path] = ()) -> Path | None:
    text = str(path_text or "").strip().strip('"').replace("\\", "/")
    if not text:
        return None
    raw = Path(text)
    candidates = [raw]
    if not raw.is_absolute():
        candidates.extend([PROJECT_ROOT / raw, Path.cwd() / raw])
    lowered = text.lower()
    for marker in ("code/", "data-new/", "result/"):
        index = lowered.find(marker)
        if index >= 0:
            candidates.append(PROJECT_ROOT / text[index:])
    for directory in fallback_dirs:
        candidates.append(directory / raw.name)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return None


def load_case_features(path: Path) -> dict[str, dict[str, str]]:
    return {row["subject_id"]: row for row in read_csv(path) if row.get("subject_id")}


def stratified_order(cases: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        groups[str(case.get("volume_group") or "unknown")].append(case)
    for values in groups.values():
        rng.shuffle(values)
    ordered: list[dict[str, Any]] = []
    keys = sorted(groups)
    while any(groups.values()):
        for key in keys:
            if groups[key]:
                ordered.append(groups[key].pop())
    return ordered


def assign_holdout_splits(
    cases: list[dict[str, Any]], seed: int, val_fraction: float, test_fraction: float
) -> dict[str, str]:
    ordered = stratified_order(cases, seed)
    test_count = max(1, round(len(ordered) * test_fraction))
    val_count = max(1, round(len(ordered) * val_fraction))
    if test_count + val_count >= len(ordered):
        raise ValueError("Validation and test fractions leave no training cases.")
    assignment = {str(case["subject_id"]): "train" for case in ordered}
    for case in ordered[:test_count]:
        assignment[str(case["subject_id"])] = "test"
    for case in ordered[test_count : test_count + val_count]:
        assignment[str(case["subject_id"])] = "val"
    return assignment


def assign_fold_splits(cases: list[dict[str, Any]], seed: int, folds: int, fold: int, val_fraction: float) -> dict[str, str]:
    if folds < 3:
        raise ValueError("Cross-validation requires at least 3 folds.")
    rng = random.Random(seed)
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(folds)]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        grouped[str(case.get("volume_group") or "unknown")].append(case)
    for group_index, key in enumerate(sorted(grouped)):
        values = grouped[key]
        rng.shuffle(values)
        offset = group_index % folds
        for index, case in enumerate(values):
            buckets[(offset + index) % folds].append(case)
    test_ids = {str(case["subject_id"]) for case in buckets[fold]}
    remaining = [case for case in cases if str(case["subject_id"]) not in test_ids]
    val_count = max(1, round(len(remaining) * val_fraction))
    val_ids = {str(case["subject_id"]) for case in stratified_order(remaining, seed + 1009 * (fold + 1))[:val_count]}
    return {
        str(case["subject_id"]): ("test" if str(case["subject_id"]) in test_ids else "val" if str(case["subject_id"]) in val_ids else "train")
        for case in cases
    }


def assign_generator_aligned_splits(
    cases: list[dict[str, Any]], run_config_path: Path, condition_metadata_path: Path, seed: int, val_fraction: float
) -> tuple[dict[str, str], dict[str, str]]:
    config = json.loads(run_config_path.read_text(encoding="utf-8"))
    metadata = read_csv(condition_metadata_path)
    subject_by_index = {int(row["index"]): row["subject_id"] for row in metadata}
    generator_train = {subject_by_index[index] for index in config.get("train_indices", []) if index in subject_by_index}
    generator_val = {subject_by_index[index] for index in config.get("val_indices", []) if index in subject_by_index}
    real_ids = {str(case["subject_id"]) for case in cases}
    generator_unseen = real_ids - generator_train - generator_val
    if not generator_train or not generator_val:
        raise ValueError("Generator run config must include train_indices and val_indices matching condition metadata.")
    eligible_train_cases = [case for case in cases if str(case["subject_id"]) in generator_train]
    val_count = max(1, round(len(eligible_train_cases) * val_fraction))
    downstream_val = {str(case["subject_id"]) for case in stratified_order(eligible_train_cases, seed)[:val_count]}
    assignment = {}
    provenance = {}
    for subject_id in sorted(real_ids):
        if subject_id in generator_val or subject_id in generator_unseen:
            assignment[subject_id] = "test"
        elif subject_id in downstream_val:
            assignment[subject_id] = "val"
        else:
            assignment[subject_id] = "train"
        provenance[subject_id] = (
            "generator_train" if subject_id in generator_train else "generator_val" if subject_id in generator_val else "generator_unseen"
        )
    return assignment, provenance


def reserve_sources_for_training(
    assignment: dict[str, str], cases: list[dict[str, Any]], forced_train_ids: set[str], seed: int
) -> dict[str, str]:
    """Swap generated-sample sources into train without changing split sizes."""
    rng = random.Random(seed)
    group_by_subject = {str(case["subject_id"]): str(case.get("volume_group") or "unknown") for case in cases}
    result = dict(assignment)
    for subject_id in sorted(forced_train_ids):
        heldout_split = result.get(subject_id)
        if heldout_split not in {"val", "test"}:
            continue
        same_group = [
            candidate
            for candidate, split in result.items()
            if split == "train"
            and candidate not in forced_train_ids
            and group_by_subject.get(candidate) == group_by_subject.get(subject_id)
        ]
        fallback = [candidate for candidate, split in result.items() if split == "train" and candidate not in forced_train_ids]
        candidates = same_group or fallback
        if not candidates:
            raise RuntimeError("Unable to reserve generated-sample sources for the training split.")
        replacement = rng.choice(candidates)
        result[replacement] = heldout_split
        result[subject_id] = "train"
    return result


def real_cases(args: argparse.Namespace) -> list[dict[str, Any]]:
    features = load_case_features(args.case_features)
    cases: list[dict[str, Any]] = []
    for row in read_csv(args.real_metadata):
        subject_id = row.get("subject_id", "").strip()
        image_path = resolve_project_path(row.get("image_path", ""))
        mask_path = resolve_project_path(row.get("mask_path", ""))
        if not subject_id or image_path is None or mask_path is None:
            continue
        feature = features.get(subject_id, {})
        cases.append(
            {
                "sample_id": f"real_{subject_id}",
                "subject_id": subject_id,
                "source_subject_id": subject_id,
                "source_subjects": subject_id,
                "image_path": str(image_path),
                "mask_path": str(mask_path),
                "source_type": "real",
                "is_synthetic": 0,
                "volume_group": feature.get("volume_group", "unknown"),
                "lesion_voxels": feature.get("lesion_voxels", ""),
                "pattern": feature.get("pattern", "unknown"),
                "generator_scope": "none",
            }
        )
    if not cases:
        raise RuntimeError(f"No valid real image/mask pairs were found in {args.real_metadata}")
    return sorted(cases, key=lambda row: str(row["subject_id"]))


def qc_pass_map(path: Path, id_fields: tuple[str, ...]) -> dict[tuple[str, ...], bool]:
    result: dict[tuple[str, ...], bool] = {}
    for row in read_csv(path):
        key = tuple(row.get(field, "") for field in id_fields)
        result[key] = str(row.get("qc_pass", "0")).strip().lower() in {"1", "true", "yes"}
    return result


def load_traditional(args: argparse.Namespace) -> list[dict[str, Any]]:
    qc = qc_pass_map(args.traditional_qc, ("subject_id", "variant_id"))
    image_dir = args.traditional_metadata.parent / "images"
    mask_dir = args.traditional_metadata.parent / "lesion_masks"
    rows = []
    for row in read_csv(args.traditional_metadata):
        source_id = row.get("source_subject_id", "")
        variant = row.get("variant_id", "")
        if not qc.get((source_id, variant), False):
            continue
        image_path = resolve_project_path(row.get("image_path", ""), [image_dir])
        mask_path = resolve_project_path(row.get("mask_path", ""), [mask_dir])
        if image_path is None or mask_path is None:
            continue
        rows.append(
            {
                "sample_id": row.get("subject_id") or f"traditional_{source_id}_{variant}",
                "subject_id": row.get("subject_id") or f"{source_id}_aug{variant}",
                "source_subject_id": source_id,
                "source_subjects": source_id,
                "image_path": str(image_path),
                "mask_path": str(mask_path),
                "source_type": "traditional",
                "is_synthetic": 1,
                "volume_group": row.get("volume_group", "unknown"),
                "lesion_voxels": "",
                "pattern": row.get("pattern", "unknown"),
                "generator_scope": "train_source_only",
            }
        )
    return rows


def load_copy_paste(args: argparse.Namespace) -> list[dict[str, Any]]:
    qc = qc_pass_map(args.copy_paste_qc, ("synthetic_id",))
    image_dir = args.copy_paste_metadata.parent / "images"
    mask_dir = args.copy_paste_metadata.parent / "lesion_masks"
    rows = []
    for row in read_csv(args.copy_paste_metadata):
        sample_id = row.get("subject_id", "")
        target_id = row.get("source_subject_id", "")
        donor_id = row.get("donor_subject_id", "")
        if not qc.get((sample_id,), False):
            continue
        image_path = resolve_project_path(row.get("image_path", ""), [image_dir])
        mask_path = resolve_project_path(row.get("mask_path", ""), [mask_dir])
        if image_path is None or mask_path is None:
            continue
        rows.append(
            {
                "sample_id": sample_id,
                "subject_id": sample_id,
                "source_subject_id": target_id,
                "source_subjects": ";".join(value for value in (target_id, donor_id) if value),
                "image_path": str(image_path),
                "mask_path": str(mask_path),
                "source_type": "copy_paste",
                "is_synthetic": 1,
                "volume_group": row.get("volume_group", "unknown"),
                "lesion_voxels": "",
                "pattern": row.get("pattern", "unknown"),
                "generator_scope": "train_target_and_donor_only",
            }
        )
    return rows


def load_step13(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.step13_config is None or not args.step13_config.exists():
        return []
    payload = json.loads(args.step13_config.read_text(encoding="utf-8"))
    image_dir = args.step13_config.parent / "generated_mri"
    rows = []
    for index, metadata in enumerate(payload.get("condition_metadata", [])):
        if metadata.get("experiment") != "same_foreground_different_lesion":
            continue
        if metadata.get("variant_name") == "zero_lesion" or metadata.get("lesion_index") is None:
            continue
        foreground = metadata.get("foreground_metadata", {})
        lesion = metadata.get("lesion_metadata", {})
        foreground_id = str(foreground.get("subject_id", ""))
        lesion_id = str(lesion.get("subject_id", ""))
        image_path = image_dir / f"sample_{index:03d}.nii.gz"
        mask_path = resolve_project_path(str(lesion.get("mask_path", "")))
        if not image_path.exists() or mask_path is None:
            continue
        rows.append(
            {
                "sample_id": f"step13_{index:03d}",
                "subject_id": f"step13_{index:03d}",
                "source_subject_id": lesion_id,
                "source_subjects": ";".join(value for value in (foreground_id, lesion_id) if value),
                "image_path": str(image_path.resolve()),
                "mask_path": str(mask_path),
                "source_type": "step13",
                "is_synthetic": 1,
                "volume_group": "unknown",
                "lesion_voxels": lesion.get("lesion_voxels_image", ""),
                "pattern": "unknown",
                "generator_scope": "global_generator_train66_val12",
            }
        )
    return rows


def load_upgraded(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.upgraded_config is None or not args.upgraded_config.exists():
        return []
    payload = json.loads(args.upgraded_config.read_text(encoding="utf-8"))
    image_dir = args.upgraded_config.parent / "generated_mri"
    rows = []
    for index, metadata in enumerate(payload.get("condition_metadata", [])):
        subject_id = str(metadata.get("subject_id", ""))
        image_path = image_dir / f"sample_{index:03d}.nii.gz"
        mask_path = resolve_project_path(str(metadata.get("mask_path", "")))
        if not subject_id or not image_path.exists() or mask_path is None:
            continue
        rows.append(
            {
                "sample_id": f"upgraded_{index:03d}",
                "subject_id": f"upgraded_{index:03d}",
                "source_subject_id": subject_id,
                "source_subjects": subject_id,
                "image_path": str(image_path.resolve()),
                "mask_path": str(mask_path),
                "source_type": "upgraded",
                "is_synthetic": 1,
                "volume_group": "unknown",
                "lesion_voxels": metadata.get("lesion_voxels_image", ""),
                "pattern": "unknown",
                "generator_scope": "global_generator_train66_val12",
            }
        )
    return rows


def load_step18_generated(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.step18_generated_config is None or not args.step18_generated_config.exists():
        return []
    payload = json.loads(args.step18_generated_config.read_text(encoding="utf-8"))
    image_dir = args.step18_generated_config.parent / "generated_mri"
    qc_path = args.step18_generated_config.parent / "generated_qc.csv"
    qc_by_index = {int(row["sample_index"]): row for row in read_csv(qc_path)}
    if not qc_by_index:
        raise RuntimeError(f"Step18 generated samples require generated_qc.csv: {qc_path}")
    rows = []
    for index, metadata in enumerate(payload.get("condition_metadata", [])):
        if str(qc_by_index.get(index, {}).get("qc_pass", "0")).lower() not in {"1", "true", "yes"}:
            continue
        subject_id = str(metadata.get("subject_id", ""))
        image_path = image_dir / f"sample_{index:05d}.nii.gz"
        if not image_path.exists():
            image_path = image_dir / f"sample_{index:03d}.nii.gz"
        mask_path = resolve_project_path(str(metadata.get("mask_path", "")))
        if not subject_id or not image_path.exists() or mask_path is None:
            continue
        rows.append(
            {
                "sample_id": f"step18_generated_{index:05d}",
                "subject_id": f"step18_generated_{index:05d}",
                "source_subject_id": subject_id,
                "source_subjects": subject_id,
                "image_path": str(image_path.resolve()),
                "mask_path": str(mask_path),
                "source_type": "step13",
                "is_synthetic": 1,
                "volume_group": "unknown",
                "lesion_voxels": metadata.get("lesion_voxels_image", ""),
                "pattern": "unknown",
                "generator_scope": payload.get("generator_scope", "step12_global_checkpoint_train_split_condition"),
            }
        )
    return rows


def load_step16c(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Load only QC-approved lesion-conditioned Step16D samples."""
    if args.step16c_config is None or not args.step16c_config.exists():
        return []
    payload = json.loads(args.step16c_config.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "step16d_formal_synthetic_export_v1":
        raise RuntimeError(f"Unsupported Step16C/16D formal config: {args.step16c_config}")
    if payload.get("primary_step18_branch") != "lesion_conditioned" or payload.get("lesion_null_in_primary_segmentation_augmentation") is not False:
        raise RuntimeError("Step16D config does not enforce the frozen lesion-only primary Step18 policy.")
    gate_path = resolve_project_path(str(payload.get("formal_gate", "")))
    if gate_path is None:
        raise RuntimeError("Step16D formal gate is missing.")
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if gate.get("status") != "PASS" or gate.get("step18_authorized") is not True or gate.get("test_used") is not False:
        raise RuntimeError("Step16D formal synthesis has not passed the locked numeric + visual gate.")
    if gate.get("sampling_config_sha256") != sha256_file(args.step16c_config):
        raise RuntimeError("Step16D sampling config changed after its formal gate.")
    qc_path = resolve_project_path(str(gate.get("final_qc", "")))
    if qc_path is None or gate.get("final_qc_sha256") != sha256_file(qc_path):
        raise RuntimeError("Step16D final QC table is missing or changed after its formal gate.")
    qc_by_index = {int(row["sample_index"]): row for row in read_csv(qc_path)}
    rows = []
    for metadata in payload.get("condition_metadata", []):
        index = int(metadata.get("sample_index", -1))
        if metadata.get("branch") != "lesion_conditioned":
            continue
        qc = qc_by_index.get(index, {})
        if str(qc.get("qc_pass", "0")).lower() not in {"1", "true", "yes"}:
            continue
        source_id = str(metadata.get("source_subject_id") or metadata.get("subject_id") or "")
        if metadata.get("source_split") != "train" or not source_id:
            raise RuntimeError("Step16D sample lacks train-only source provenance.")
        image_path = resolve_project_path(str(metadata.get("image_path", "")))
        mask_path = resolve_project_path(str(metadata.get("mask_path", "")))
        if image_path is None or mask_path is None:
            raise RuntimeError(f"Step16D generated image/mask is missing for sample {index}.")
        rows.append(
            {
                "sample_id": str(metadata.get("sample_id") or f"step16c_{index:05d}"),
                "subject_id": str(metadata.get("sample_id") or f"step16c_{index:05d}"),
                "source_subject_id": source_id,
                "source_subjects": str(metadata.get("source_subjects") or source_id),
                "image_path": str(image_path.resolve()),
                "mask_path": str(mask_path.resolve()),
                "source_type": "step16c",
                "is_synthetic": 1,
                "volume_group": "unknown",
                "lesion_voxels": metadata.get("lesion_voxels_image", ""),
                "pattern": "unknown",
                "generator_scope": "fixed_56_train_conditions_only",
            }
        )
    if len({row["source_subject_id"] for row in rows}) != 56:
        raise RuntimeError("Step16D primary pool must retain all 56 train source subjects after QC.")
    return rows


def source_set(row: dict[str, Any]) -> set[str]:
    return {value for value in str(row.get("source_subjects", "")).split(";") if value}


def balanced_cap(rows: list[dict[str, Any]], cap: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("source_subject_id") or row.get("sample_id"))].append(row)
    for values in groups.values():
        rng.shuffle(values)
    keys = list(groups)
    rng.shuffle(keys)
    selected: list[dict[str, Any]] = []
    while keys and (cap < 0 or len(selected) < cap):
        remaining_keys = []
        for key in keys:
            if groups[key] and (cap < 0 or len(selected) < cap):
                selected.append(groups[key].pop())
            if groups[key]:
                remaining_keys.append(key)
        keys = remaining_keys
    return selected


def filter_and_cap(rows: list[dict[str, Any]], train_ids: set[str], cap: int, seed: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    accepted = [row for row in rows if source_set(row) and source_set(row).issubset(train_ids)]
    rejected = len(rows) - len(accepted)
    accepted = balanced_cap(accepted, cap, seed)
    return accepted, {"available": len(rows), "rejected_source_leakage": rejected, "selected": len(accepted)}


def build_for_split(
    args: argparse.Namespace,
    cases: list[dict[str, Any]],
    assignment: dict[str, str],
    split_name: str,
    generator_provenance: dict[str, str] | None = None,
) -> dict[str, Any]:
    real_rows = []
    for case in cases:
        row = dict(case)
        row["split"] = assignment[str(case["subject_id"])]
        row["generator_provenance"] = (generator_provenance or {}).get(str(case["subject_id"]), "unknown")
        real_rows.append(row)
    train_ids = {subject_id for subject_id, split in assignment.items() if split == "train"}
    heldout_ids = {subject_id for subject_id, split in assignment.items() if split in {"val", "test"}}
    real_train_count = sum(row["split"] == "train" for row in real_rows)
    synthetic_cap = max(1, round(real_train_count * args.synthetic_ratio))

    candidates = {
        "traditional": load_traditional(args),
        "copy_paste": load_copy_paste(args),
        "step13": load_step18_generated(args) or load_step13(args),
        "step16c": load_step16c(args),
        "upgraded": load_upgraded(args),
    }
    selected: dict[str, list[dict[str, Any]]] = {}
    audit: dict[str, Any] = {}
    for index, (name, rows) in enumerate(candidates.items()):
        chosen, counts = filter_and_cap(rows, train_ids, synthetic_cap, args.seed + index * 7919)
        for row in chosen:
            row["split"] = "train"
        selected[name] = chosen
        audit[name] = counts

    if args.match_primary_synthetic_count:
        primary_names = ("traditional", "copy_paste", "step13", "step16c")
        available_primary = [len(selected[name]) for name in primary_names if selected[name]]
        matched_count = min(available_primary) if available_primary else 0
        for index, name in enumerate(primary_names):
            selected[name] = balanced_cap(selected[name], matched_count, args.seed + 50021 + index)
            audit[name]["matched_selected"] = len(selected[name])
        audit["matched_primary_synthetic_count"] = matched_count

    output_dir = args.output_dir / split_name
    group_rows: dict[str, list[dict[str, Any]]] = {
        "real_only": real_rows,
        "traditional": real_rows + selected["traditional"],
        "copy_paste": real_rows + selected["copy_paste"],
    }
    if selected["step13"]:
        group_rows["step13"] = real_rows + selected["step13"]
    if selected["step16c"]:
        group_rows["step16c"] = real_rows + selected["step16c"]
    if selected["upgraded"]:
        group_rows["upgraded"] = real_rows + selected["upgraded"]
    if selected["step13"]:
        group_rows["synthetic_only"] = [row for row in real_rows if row["split"] != "train"] + selected["step13"]

    manifest_index: dict[str, Any] = {}
    leakage_errors: list[dict[str, Any]] = []
    for group, rows in group_rows.items():
        path = output_dir / f"{group}.csv"
        portable_rows = []
        for row in rows:
            portable_row = dict(row)
            portable_row["image_path"] = portable_path(Path(str(row["image_path"])))
            portable_row["mask_path"] = portable_path(Path(str(row["mask_path"])))
            portable_rows.append(portable_row)
        write_csv(path, portable_rows)
        train_rows = [row for row in rows if row["split"] == "train"]
        for row in train_rows:
            overlap = source_set(row) & heldout_ids
            if overlap:
                leakage_errors.append({"group": group, "sample_id": row["sample_id"], "heldout_sources": sorted(overlap)})
        manifest_index[group] = {
            "path": portable_path(path),
            "train": len(train_rows),
            "val": sum(row["split"] == "val" for row in rows),
            "test": sum(row["split"] == "test" for row in rows),
            "synthetic_train": sum(row["split"] == "train" and int(row["is_synthetic"]) == 1 for row in rows),
        }

    split_rows = [
        {
            "subject_id": subject_id,
            "split": split,
            "generator_provenance": (generator_provenance or {}).get(subject_id, "unknown"),
        }
        for subject_id, split in sorted(assignment.items())
    ]
    write_csv(output_dir / "subject_split.csv", split_rows)
    leakage_report = {
        "passed": not leakage_errors,
        "checked_rule": "Every training sample source_subjects value must belong to the downstream training split.",
        "generator_scope_warning": (
            "generator_val test subjects did not contribute generator gradients but did contribute checkpoint selection; "
            "generator_unseen subjects were absent from the 78-case generator dataset. Treat the combined holdout as exploratory "
            "and report provenance subgroups separately."
        ),
        "heldout_subjects": sorted(heldout_ids),
        "heldout_generator_provenance": {
            label: sum((generator_provenance or {}).get(subject_id, "unknown") == label for subject_id in heldout_ids)
            for label in sorted({(generator_provenance or {}).get(subject_id, "unknown") for subject_id in heldout_ids})
        },
        "candidate_audit": audit,
        "errors": leakage_errors,
    }
    write_json(output_dir / "leakage_report.json", leakage_report)
    write_json(output_dir / "manifest_index.json", manifest_index)
    if leakage_errors:
        raise RuntimeError(f"Leakage audit failed for {split_name}; inspect {output_dir / 'leakage_report.json'}")
    return {"split": split_name, "manifests": manifest_index, "leakage_report": portable_path(output_dir / "leakage_report.json")}


def build(args: argparse.Namespace) -> None:
    cases = real_cases(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    forced_train_ids: set[str] = set()
    if args.reserve_generated_sources_for_train:
        for row in (load_step18_generated(args) or load_step13(args)) + load_step16c(args) + load_upgraded(args):
            forced_train_ids.update(source_set(row))
    outputs = []
    if args.fixed_subject_split is not None:
        if args.folds != 1:
            raise ValueError("--fixed-subject-split cannot be combined with --folds other than 1.")
        fixed_rows = read_csv(args.fixed_subject_split)
        assignment = {row["subject_id"]: row["split"] for row in fixed_rows}
        provenance = {row["subject_id"]: row.get("generator_provenance", "unknown") for row in fixed_rows}
        real_ids = {str(case["subject_id"]) for case in cases}
        if set(assignment) != real_ids or set(assignment.values()) - {"train", "val", "test"}:
            raise ValueError("Fixed subject split must contain every real subject exactly once with train/val/test labels.")
        outputs.append(build_for_split(args, cases, assignment, "holdout", provenance))
    elif args.folds == 1:
        if args.generator_run_config is not None and args.generator_run_config.exists() and args.condition_metadata.exists():
            assignment, provenance = assign_generator_aligned_splits(
                cases, args.generator_run_config, args.condition_metadata, args.seed, args.val_fraction
            )
        else:
            assignment = assign_holdout_splits(cases, args.seed, args.val_fraction, args.test_fraction)
            provenance = {subject_id: "unknown" for subject_id in assignment}
        assignment = reserve_sources_for_training(assignment, cases, forced_train_ids, args.seed + 17)
        outputs.append(build_for_split(args, cases, assignment, "holdout", provenance))
    else:
        for fold in range(args.folds):
            assignment = assign_fold_splits(cases, args.seed, args.folds, fold, args.val_fraction)
            assignment = reserve_sources_for_training(assignment, cases, forced_train_ids, args.seed + 17 + fold)
            outputs.append(build_for_split(args, cases, assignment, f"fold_{fold}"))
    required_groups = [group.strip() for group in args.required_groups.split(",") if group.strip()]
    validate_required_groups(outputs, required_groups)
    write_json(
        args.output_dir / "build_summary.json",
        {
            "seed": args.seed,
            "folds": args.folds,
            "real_case_count": len(cases),
            "synthetic_ratio": args.synthetic_ratio,
            "fixed_subject_split": str(args.fixed_subject_split) if args.fixed_subject_split else None,
            "reserved_generated_source_subjects": sorted(forced_train_ids),
            "outputs": outputs,
        },
    )
    print(f"[done] Step18 manifests: {args.output_dir}", flush=True)


def validate_required_groups(outputs: list[dict[str, Any]], required_groups: list[str]) -> None:
    """Reject an incomplete comparison set before it can be treated as final."""
    for output in outputs:
        available = set(output["manifests"])
        missing = [group for group in required_groups if group not in available]
        if missing:
            raise RuntimeError(
                f"Required Step18 groups are missing for {output['split']}: {missing}. "
                f"Available: {sorted(available)}"
            )


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Build leakage-audited Step18 experiment manifests.")
    result.add_argument("--real-metadata", type=Path, default=Path("data-new/BONBID_HIE/metadata.csv"))
    result.add_argument("--case-features", type=Path, default=Path("code/step_6_lesion_prior_modeling/outputs/lesion_case_features.csv"))
    result.add_argument("--traditional-metadata", type=Path, default=Path("code/step_7_baseline_methods/7.1traditional_augmentation/outputs/augmented_metadata.csv"))
    result.add_argument("--traditional-qc", type=Path, default=Path("code/step_7_baseline_methods/7.1traditional_augmentation/outputs/qc_augmented_cases.csv"))
    result.add_argument("--copy-paste-metadata", type=Path, default=Path("code/step_7_baseline_methods/7.2lesion_copy_paste/outputs/synthetic_metadata.csv"))
    result.add_argument("--copy-paste-qc", type=Path, default=Path("code/step_7_baseline_methods/7.2lesion_copy_paste/outputs/qc_synthetic_cases.csv"))
    result.add_argument("--step13-config", type=Path, default=None, help="Optional legacy Step13b config; prefer --step18-generated-config for the primary analysis.")
    result.add_argument("--step18-generated-config", type=Path, default=None)
    result.add_argument("--step16c-config", type=Path, default=None, help="QC-gated Step16D formal sampling_config.json.")
    result.add_argument("--upgraded-config", type=Path, default=None)
    result.add_argument("--output-dir", type=Path, default=STEP_DIR / "datasets" / "step18_default")
    result.add_argument("--fixed-subject-split", type=Path, default=None, help="Reuse a locked subject_split.csv when rebuilding final manifests.")
    result.add_argument(
        "--generator-run-config",
        type=Path,
        default=Path("code/step_12_lesion_aware_latent_diffusion/outputs/lesion_aware_ldm_600ep_bs8_mc64_20260624_161142/run_config.json"),
        help="Align the holdout test set to subjects excluded from generator gradient training.",
    )
    result.add_argument(
        "--condition-metadata",
        type=Path,
        default=Path("code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset/anatomy_condition_metadata.csv"),
    )
    result.add_argument("--random-holdout", dest="generator_run_config", action="store_const", const=None)
    result.add_argument("--seed", type=int, default=20260718)
    result.add_argument("--folds", type=int, default=1, help="1 for a fixed holdout split; >=3 for cross-validation manifests.")
    result.add_argument("--val-fraction", type=float, default=0.15)
    result.add_argument("--test-fraction", type=float, default=0.15)
    result.add_argument("--synthetic-ratio", type=float, default=1.0, help="Maximum synthetic training samples per real training sample.")
    result.add_argument("--match-primary-synthetic-count", action="store_true", default=True)
    result.add_argument("--allow-unmatched-primary-counts", dest="match_primary_synthetic_count", action="store_false")
    result.add_argument("--reserve-generated-sources-for-train", action="store_true", default=True)
    result.add_argument("--allow-generated-sources-in-holdout", dest="reserve_generated_sources_for_train", action="store_false")
    result.add_argument(
        "--required-groups",
        type=str,
        default="",
        help="Comma-separated groups that must exist in every emitted manifest index.",
    )
    return result


if __name__ == "__main__":
    build(parser().parse_args())
