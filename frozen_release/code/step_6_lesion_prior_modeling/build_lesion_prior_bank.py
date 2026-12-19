#!/usr/bin/env python
"""Step 6: lesion prior modeling for BONBID-HIE.

This script reads preprocessed BONBID-HIE MRI/ADC volumes and lesion masks,
extracts lesion morphology/location/intensity statistics, and builds a
machine-readable Lesion Prior Bank for later lesion-conditioned generation.

The implementation only requires numpy for the core CSV/JSON outputs. If
scipy/nibabel/matplotlib are installed, the script can still benefit from them,
but it does not depend on them in the current project environment.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import struct
import sys
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("Missing dependency: numpy. Install it with `pip install numpy`.") from exc

try:
    from PIL import Image, ImageDraw
except ImportError:  # pragma: no cover
    Image = None
    ImageDraw = None


DEFAULT_DATA_ROOT = Path("data-new/BONBID_HIE")
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

NIFTI_DTYPES = {
    2: np.uint8,
    4: np.int16,
    8: np.int32,
    16: np.float32,
    64: np.float64,
    256: np.int8,
    512: np.uint16,
    768: np.uint32,
}


@dataclass
class NiftiVolume:
    data: np.ndarray
    spacing: tuple[float, float, float]
    path: Path


@dataclass
class Case:
    subject_id: str
    image_path: Path | None
    mask_path: Path
    split: str = ""
    image_type: str = ""


@dataclass
class Component:
    component_id: int
    voxel_count: int
    volume_mm3: float
    centroid_voxel: tuple[float, float, float]
    bbox_min: tuple[int, int, int]
    bbox_max: tuple[int, int, int]
    side: str


def open_binary(path: Path) -> bytes:
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as f:
            return f.read()
    return path.read_bytes()


def read_nifti(path: Path) -> NiftiVolume:
    """Read a simple 3D NIfTI-1 .nii or .nii.gz file.

    The reader supports the scalar datatypes used by this project. It keeps
    voxel order consistent with nibabel's array shape convention by reshaping
    with Fortran order, because the first NIfTI dimension is stored fastest.
    """

    raw = open_binary(path)
    if len(raw) < 352:
        raise ValueError(f"NIfTI file is too small or empty: {path}")

    sizeof_hdr_le = struct.unpack("<i", raw[:4])[0]
    sizeof_hdr_be = struct.unpack(">i", raw[:4])[0]
    if sizeof_hdr_le == 348:
        endian = "<"
    elif sizeof_hdr_be == 348:
        endian = ">"
    else:
        raise ValueError(f"Invalid NIfTI header size in {path}")

    dim = struct.unpack(endian + "8h", raw[40:56])
    ndim = int(dim[0])
    if ndim < 3:
        raise ValueError(f"Expected a 3D NIfTI volume, got dim={dim} in {path}")
    shape = tuple(int(x) for x in dim[1:4])

    datatype = struct.unpack(endian + "h", raw[70:72])[0]
    bitpix = struct.unpack(endian + "h", raw[72:74])[0]
    pixdim = struct.unpack(endian + "8f", raw[76:108])
    vox_offset = int(round(struct.unpack(endian + "f", raw[108:112])[0]))
    scl_slope = struct.unpack(endian + "f", raw[112:116])[0]
    scl_inter = struct.unpack(endian + "f", raw[116:120])[0]

    if datatype not in NIFTI_DTYPES:
        raise ValueError(f"Unsupported NIfTI datatype {datatype} in {path}")
    dtype = np.dtype(NIFTI_DTYPES[datatype]).newbyteorder(endian)
    expected_bytes = math.prod(shape) * (bitpix // 8)
    payload = raw[vox_offset : vox_offset + expected_bytes]
    if len(payload) != expected_bytes:
        raise ValueError(f"NIfTI payload size mismatch in {path}")

    data = np.frombuffer(payload, dtype=dtype).reshape(shape, order="F")
    data = np.asarray(data)
    if scl_slope not in (0.0, 1.0) and np.isfinite(scl_slope):
        data = data.astype(np.float32) * scl_slope + scl_inter
    elif scl_inter not in (0.0,):
        data = data.astype(np.float32) + scl_inter

    spacing = tuple(float(abs(x)) if float(abs(x)) > 0 else 1.0 for x in pixdim[1:4])
    return NiftiVolume(data=data, spacing=spacing, path=path)


def write_nifti_float32(path: Path, data: np.ndarray, spacing: tuple[float, float, float]) -> None:
    """Write a minimal single-file NIfTI-1 volume for heatmap inspection."""

    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(data, dtype=np.float32)
    header = bytearray(348)
    struct.pack_into("<i", header, 0, 348)
    struct.pack_into("<8h", header, 40, 3, arr.shape[0], arr.shape[1], arr.shape[2], 1, 1, 1, 1)
    struct.pack_into("<h", header, 70, 16)
    struct.pack_into("<h", header, 72, 32)
    struct.pack_into("<8f", header, 76, 0.0, float(spacing[0]), float(spacing[1]), float(spacing[2]), 0, 0, 0, 0)
    struct.pack_into("<f", header, 108, 352.0)
    struct.pack_into("<f", header, 112, 1.0)
    struct.pack_into("<f", header, 116, 0.0)
    header[344:348] = b"n+1\0"
    payload = bytes(header) + b"\0\0\0\0" + arr.tobytes(order="F")
    with gzip.open(path, "wb") as f:
        f.write(payload)


def parse_label_list(text: str) -> set[int]:
    if not text:
        return set()
    labels: set[int] = set()
    for item in text.replace(";", ",").split(","):
        item = item.strip()
        if item:
            labels.add(int(item))
    return labels


def resolve_path(path_text: str, data_root: Path) -> Path:
    path = Path(path_text.replace("\\", "/"))
    candidates = [path]
    if not path.is_absolute():
        candidates.extend([data_root / path, data_root.parent.parent / path, Path.cwd() / path])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return path


def load_cases(data_root: Path) -> list[Case]:
    metadata_path = data_root / "metadata.csv"
    cases: list[Case] = []
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                mask_text = row.get("mask_path", "").strip()
                if not mask_text:
                    continue
                image_text = row.get("image_path", "").strip()
                subject_id = row.get("subject_id", "").strip() or Path(mask_text).name.replace("_lesion.nii.gz", "")
                cases.append(
                    Case(
                        subject_id=subject_id,
                        image_path=resolve_path(image_text, data_root) if image_text else None,
                        mask_path=resolve_path(mask_text, data_root),
                        split=row.get("split", "").strip(),
                        image_type=row.get("image_type", "").strip(),
                    )
                )
        return cases

    image_dir = data_root / "images"
    mask_dir = data_root / "lesion_masks"
    for mask_path in sorted(mask_dir.glob("*.nii.gz")):
        subject_id = mask_path.name.replace("_lesion.nii.gz", "")
        image_path = image_dir / f"{subject_id}.nii.gz"
        cases.append(Case(subject_id=subject_id, image_path=image_path if image_path.exists() else None, mask_path=mask_path))
    return cases


def find_tissue_mask(tissue_mask_dir: Path | None, subject_id: str) -> Path | None:
    if tissue_mask_dir is None or not tissue_mask_dir.exists():
        return None
    patterns = [
        f"{subject_id}.nii.gz",
        f"{subject_id}_tissue.nii.gz",
        f"{subject_id}_seg.nii.gz",
        f"{subject_id}_dseg.nii.gz",
        f"*{subject_id}*.nii.gz",
    ]
    for pattern in patterns:
        matches = sorted(tissue_mask_dir.glob(pattern))
        if matches:
            return matches[0]
    return None


def make_neighbors(connectivity: int) -> list[tuple[int, int, int]]:
    offsets: list[tuple[int, int, int]] = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == dy == dz == 0:
                    continue
                manhattan = abs(dx) + abs(dy) + abs(dz)
                if connectivity == 6 and manhattan != 1:
                    continue
                if connectivity == 18 and manhattan > 2:
                    continue
                offsets.append((dx, dy, dz))
    return offsets


def connected_components(mask: np.ndarray, spacing: tuple[float, float, float], connectivity: int) -> list[Component]:
    mask_bool = np.asarray(mask, dtype=bool)
    visited = np.zeros(mask_bool.shape, dtype=bool)
    starts = np.argwhere(mask_bool)
    neighbors = make_neighbors(connectivity)
    voxel_volume = float(spacing[0] * spacing[1] * spacing[2])
    components: list[Component] = []
    shape = mask_bool.shape

    for start_arr in starts:
        sx, sy, sz = (int(v) for v in start_arr)
        if visited[sx, sy, sz]:
            continue

        queue: deque[tuple[int, int, int]] = deque([(sx, sy, sz)])
        visited[sx, sy, sz] = True
        count = 0
        sums = [0.0, 0.0, 0.0]
        mins = [sx, sy, sz]
        maxs = [sx, sy, sz]

        while queue:
            x, y, z = queue.popleft()
            count += 1
            sums[0] += x
            sums[1] += y
            sums[2] += z
            if x < mins[0]:
                mins[0] = x
            if y < mins[1]:
                mins[1] = y
            if z < mins[2]:
                mins[2] = z
            if x > maxs[0]:
                maxs[0] = x
            if y > maxs[1]:
                maxs[1] = y
            if z > maxs[2]:
                maxs[2] = z

            for dx, dy, dz in neighbors:
                nx, ny, nz = x + dx, y + dy, z + dz
                if nx < 0 or ny < 0 or nz < 0 or nx >= shape[0] or ny >= shape[1] or nz >= shape[2]:
                    continue
                if mask_bool[nx, ny, nz] and not visited[nx, ny, nz]:
                    visited[nx, ny, nz] = True
                    queue.append((nx, ny, nz))

        centroid = (sums[0] / count, sums[1] / count, sums[2] / count)
        side = classify_side_from_x(centroid[0], shape[0])
        components.append(
            Component(
                component_id=len(components) + 1,
                voxel_count=count,
                volume_mm3=count * voxel_volume,
                centroid_voxel=centroid,
                bbox_min=(mins[0], mins[1], mins[2]),
                bbox_max=(maxs[0], maxs[1], maxs[2]),
                side=side,
            )
        )
    return components


def classify_side_from_x(x_value: float, x_size: int) -> str:
    midpoint = (x_size - 1) / 2.0
    tolerance = max(1.0, x_size * 0.02)
    if x_value < midpoint - tolerance:
        return "left"
    if x_value > midpoint + tolerance:
        return "right"
    return "midline"


def safe_quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def finite_stats(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {
            "mean": math.nan,
            "std": math.nan,
            "p05": math.nan,
            "p50": math.nan,
            "p95": math.nan,
        }
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "p05": float(np.percentile(values, 5)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
    }


def brain_voxel_count_from_image(image: np.ndarray | None, fallback_total: int) -> int:
    if image is None:
        return fallback_total
    finite = np.isfinite(image)
    nonzero = finite & (np.abs(image) > 1e-6)
    count = int(nonzero.sum())
    return count if count > 0 else fallback_total


def nearest_distance_mm(
    source_mask: np.ndarray,
    target_mask: np.ndarray,
    spacing: tuple[float, float, float],
    max_source_points: int = 5000,
    max_target_points: int = 100000,
) -> float:
    source = np.argwhere(source_mask)
    target = np.argwhere(target_mask)
    if source.size == 0 or target.size == 0:
        return math.nan

    if len(source) > max_source_points:
        step = max(1, len(source) // max_source_points)
        source = source[::step][:max_source_points]
    if len(target) > max_target_points:
        step = max(1, len(target) // max_target_points)
        target = target[::step][:max_target_points]

    source = source.astype(np.float32) * np.asarray(spacing, dtype=np.float32)
    target = target.astype(np.float32) * np.asarray(spacing, dtype=np.float32)
    best = math.inf
    chunk_size = 512
    target_norm = np.sum(target * target, axis=1)
    for start in range(0, len(source), chunk_size):
        chunk = source[start : start + chunk_size]
        chunk_norm = np.sum(chunk * chunk, axis=1)[:, None]
        d2 = chunk_norm + target_norm[None, :] - 2.0 * chunk @ target.T
        local = float(np.min(d2))
        if local < best:
            best = local
    return float(math.sqrt(max(best, 0.0)))


def label_mask(data: np.ndarray, labels: set[int]) -> np.ndarray:
    if not labels:
        return np.zeros(data.shape, dtype=bool)
    rounded = np.rint(data).astype(np.int32)
    result = np.zeros(rounded.shape, dtype=bool)
    for label in labels:
        result |= rounded == int(label)
    return result


def assign_volume_group(volume: float, small_thr: float, large_thr: float) -> str:
    if volume <= 0:
        return "no_lesion"
    if volume <= small_thr:
        return "small"
    if volume <= large_thr:
        return "medium"
    return "large"


def assign_pattern(
    lesion_number: int,
    volume_group: str,
    lesion_fraction: float,
    slice_span_fraction: float,
    hemisphere: str,
    diffuse_min_lesion_fraction: float,
    diffuse_min_slice_span_fraction: float,
    diffuse_min_lesion_number: int,
) -> str:
    if volume_group == "no_lesion" or lesion_number <= 0:
        return "no_lesion"

    bilateral = hemisphere == "bilateral"
    high_fraction = lesion_fraction >= diffuse_min_lesion_fraction
    broad_span = slice_span_fraction >= diffuse_min_slice_span_fraction
    many_components = lesion_number >= diffuse_min_lesion_number
    if high_fraction:
        return "diffuse"
    if volume_group == "large" and broad_span and bilateral:
        return "diffuse"
    if volume_group == "large" and broad_span and many_components:
        return "diffuse"
    if volume_group == "large" and bilateral and many_components:
        return "diffuse"
    if lesion_number <= 1:
        return "focal"
    return "multifocal"


def make_case_row(
    case: Case,
    mask: np.ndarray,
    spacing: tuple[float, float, float],
    image: np.ndarray | None,
    tissue: np.ndarray | None,
    ventricle_labels: set[int],
    white_matter_labels: set[int],
    connectivity: int,
    min_component_volume_mm3: float,
    bilateral_min_fraction: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray]:
    lesion_mask = mask > 0
    raw_components = connected_components(lesion_mask, spacing, connectivity)
    components = [component for component in raw_components if component.volume_mm3 >= min_component_volume_mm3]
    voxel_volume = float(spacing[0] * spacing[1] * spacing[2])
    lesion_voxels = int(lesion_mask.sum())
    total_volume_mm3 = lesion_voxels * voxel_volume
    brain_voxels = brain_voxel_count_from_image(image, lesion_mask.size)
    lesion_fraction = float(lesion_voxels / brain_voxels) if brain_voxels else 0.0

    mid = lesion_mask.shape[0] // 2
    left_voxels = int(lesion_mask[:mid, :, :].sum())
    right_voxels = int(lesion_mask[mid:, :, :].sum())
    if lesion_voxels == 0:
        hemisphere = "no_lesion"
    else:
        left_fraction = left_voxels / lesion_voxels
        right_fraction = right_voxels / lesion_voxels
        midline_crossing = left_fraction >= bilateral_min_fraction and right_fraction >= bilateral_min_fraction
        hemisphere = "bilateral" if midline_crossing else ("left" if left_voxels >= right_voxels else "right")

    lesion_slices = np.where(lesion_mask.any(axis=(0, 1)))[0]
    slice_span = int(len(lesion_slices))
    slice_span_fraction = float(slice_span / lesion_mask.shape[2]) if lesion_mask.shape[2] else 0.0

    inside_stats = finite_stats(image[lesion_mask]) if image is not None and lesion_voxels else finite_stats(np.asarray([]))

    ventricle_distance = math.nan
    white_matter_distance = math.nan
    white_matter_overlap = math.nan
    ventricle_overlap = math.nan
    if tissue is not None and tissue.shape == lesion_mask.shape:
        ventricle_mask = label_mask(tissue, ventricle_labels)
        white_matter_mask = label_mask(tissue, white_matter_labels)
        if ventricle_labels:
            ventricle_overlap = float((lesion_mask & ventricle_mask).sum() / lesion_voxels) if lesion_voxels else math.nan
            ventricle_distance = nearest_distance_mm(lesion_mask, ventricle_mask, spacing)
        if white_matter_labels:
            white_matter_overlap = float((lesion_mask & white_matter_mask).sum() / lesion_voxels) if lesion_voxels else math.nan
            white_matter_distance = nearest_distance_mm(lesion_mask, white_matter_mask, spacing)

    row = {
        "subject_id": case.subject_id,
        "split": case.split,
        "image_type": case.image_type,
        "shape": "x".join(str(x) for x in lesion_mask.shape),
        "spacing": "x".join(f"{x:.4g}" for x in spacing),
        "lesion_voxels": lesion_voxels,
        "lesion_volume_mm3": total_volume_mm3,
        "lesion_volume_ml": total_volume_mm3 / 1000.0,
        "lesion_fraction_of_brain_proxy": lesion_fraction,
        "raw_lesion_number": len(raw_components),
        "lesion_number": len(components),
        "left_lesion_voxels": left_voxels,
        "right_lesion_voxels": right_voxels,
        "hemisphere": hemisphere,
        "bilateral": int(hemisphere == "bilateral"),
        "slice_span": slice_span,
        "slice_span_fraction": slice_span_fraction,
        "lesion_adc_mean": inside_stats["mean"],
        "lesion_adc_std": inside_stats["std"],
        "lesion_adc_p05": inside_stats["p05"],
        "lesion_adc_p50": inside_stats["p50"],
        "lesion_adc_p95": inside_stats["p95"],
        "lesion_to_ventricle_distance_mm": ventricle_distance,
        "lesion_to_white_matter_distance_mm": white_matter_distance,
        "lesion_ventricle_overlap_fraction": ventricle_overlap,
        "lesion_white_matter_overlap_fraction": white_matter_overlap,
    }

    component_rows: list[dict[str, Any]] = []
    for component in raw_components:
        component_rows.append(
            {
                "subject_id": case.subject_id,
                "component_id": component.component_id,
                "passes_min_volume_filter": int(component.volume_mm3 >= min_component_volume_mm3),
                "voxel_count": component.voxel_count,
                "volume_mm3": component.volume_mm3,
                "volume_ml": component.volume_mm3 / 1000.0,
                "centroid_x": component.centroid_voxel[0],
                "centroid_y": component.centroid_voxel[1],
                "centroid_z": component.centroid_voxel[2],
                "bbox_min_x": component.bbox_min[0],
                "bbox_min_y": component.bbox_min[1],
                "bbox_min_z": component.bbox_min[2],
                "bbox_max_x": component.bbox_max[0],
                "bbox_max_y": component.bbox_max[1],
                "bbox_max_z": component.bbox_max[2],
                "side": component.side,
            }
        )
    return row, component_rows, lesion_mask.astype(np.float32)


def csv_value(value: Any) -> Any:
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(row.get(key, "")) for key in fields})


def json_sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_sanitize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_sanitize(v) for v in value]
    if isinstance(value, tuple):
        return [json_sanitize(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_sanitize(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def build_prior_bank(case_rows: list[dict[str, Any]], component_rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    volumes = [float(row["lesion_volume_mm3"]) for row in case_rows if float(row["lesion_volume_mm3"]) > 0]
    small_thr = safe_quantile(volumes, args.small_quantile)
    large_thr = safe_quantile(volumes, args.large_quantile)

    for row in case_rows:
        row["volume_group"] = assign_volume_group(float(row["lesion_volume_mm3"]), small_thr, large_thr)
        row["injury_severity"] = {
            "no_lesion": "no_lesion",
            "small": "mild",
            "medium": "moderate",
            "large": "severe",
        }[row["volume_group"]]
        row["pattern"] = assign_pattern(
            int(row["lesion_number"]),
            str(row["volume_group"]),
            float(row["lesion_fraction_of_brain_proxy"]),
            float(row["slice_span_fraction"]),
            str(row["hemisphere"]),
            args.diffuse_min_lesion_fraction,
            args.diffuse_min_slice_span_fraction,
            args.diffuse_min_lesion_number,
        )
        distance = row.get("lesion_to_ventricle_distance_mm")
        row["periventricular"] = int(isinstance(distance, float) and not math.isnan(distance) and distance <= args.periventricular_mm)

    categories = {
        "no_lesion": lambda r: r["volume_group"] == "no_lesion",
        "small_lesion": lambda r: r["volume_group"] == "small",
        "medium_lesion": lambda r: r["volume_group"] == "medium",
        "large_lesion": lambda r: r["volume_group"] == "large",
        "single_lesion": lambda r: int(r["lesion_number"]) == 1,
        "multi_focal_lesion": lambda r: int(r["lesion_number"]) > 1,
        "bilateral_lesion": lambda r: r["hemisphere"] == "bilateral",
        "periventricular_lesion": lambda r: int(r.get("periventricular", 0)) == 1,
        "diffuse_lesion": lambda r: r["pattern"] == "diffuse",
        "mild_injury": lambda r: r["injury_severity"] == "mild",
        "moderate_injury": lambda r: r["injury_severity"] == "moderate",
        "severe_injury": lambda r: r["injury_severity"] == "severe",
    }

    bank: dict[str, Any] = {
        "schema_version": "1.0",
        "description": "Lesion Prior Bank built from BONBID-HIE lesion masks.",
        "thresholds": {
            "small_volume_mm3_quantile": args.small_quantile,
            "large_volume_mm3_quantile": args.large_quantile,
            "small_volume_mm3": small_thr,
            "large_volume_mm3": large_thr,
            "min_component_volume_mm3": args.min_component_volume_mm3,
            "bilateral_min_fraction": args.bilateral_min_fraction,
            "diffuse_min_lesion_fraction": args.diffuse_min_lesion_fraction,
            "diffuse_min_slice_span_fraction": args.diffuse_min_slice_span_fraction,
            "diffuse_min_lesion_number": args.diffuse_min_lesion_number,
            "periventricular_distance_mm": args.periventricular_mm,
        },
        "categories": {},
    }

    for name, predicate in categories.items():
        rows = [row for row in case_rows if predicate(row)]
        component_subjects = {row["subject_id"] for row in rows}
        comps = [
            row
            for row in component_rows
            if row["subject_id"] in component_subjects and int(row.get("passes_min_volume_filter", 1)) == 1
        ]
        volumes_mm3 = [float(row["lesion_volume_mm3"]) for row in rows]
        numbers = [int(row["lesion_number"]) for row in rows]
        bank["categories"][name] = {
            "case_count": len(rows),
            "subject_ids": [row["subject_id"] for row in rows],
            "mean_case_volume_mm3": float(np.mean(volumes_mm3)) if volumes_mm3 else None,
            "median_case_volume_mm3": float(np.median(volumes_mm3)) if volumes_mm3 else None,
            "mean_lesion_number": float(np.mean(numbers)) if numbers else None,
            "component_count": len(comps),
            "component_volume_mm3_p50": float(np.median([float(c["volume_mm3"]) for c in comps])) if comps else None,
            "hemisphere_counts": dict(Counter(row["hemisphere"] for row in rows)),
            "pattern_counts": dict(Counter(row["pattern"] for row in rows)),
        }
    return bank


def probability_table(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, float | int]]:
    counts = Counter(str(row.get(key, "")) for row in rows)
    total = sum(counts.values())
    return {
        name: {
            "count": count,
            "probability": float(count / total) if total else 0.0,
        }
        for name, count in sorted(counts.items())
    }


def numeric_summary(rows: list[dict[str, Any]], key: str) -> dict[str, float | None]:
    values = []
    for row in rows:
        value = row.get(key, "")
        if value in ("", None):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isnan(number) and not math.isinf(number):
            values.append(number)
    if not values:
        return {"min": None, "p05": None, "p25": None, "median": None, "p75": None, "p95": None, "max": None}
    return {
        "min": float(np.min(values)),
        "p05": safe_quantile(values, 0.05),
        "p25": safe_quantile(values, 0.25),
        "median": safe_quantile(values, 0.50),
        "p75": safe_quantile(values, 0.75),
        "p95": safe_quantile(values, 0.95),
        "max": float(np.max(values)),
    }


def component_size_summary(component_rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [row for row in component_rows if int(row.get("passes_min_volume_filter", 1)) == 1]
    bbox_x = [float(row["bbox_max_x"]) - float(row["bbox_min_x"]) + 1.0 for row in rows]
    bbox_y = [float(row["bbox_max_y"]) - float(row["bbox_min_y"]) + 1.0 for row in rows]
    bbox_z = [float(row["bbox_max_z"]) - float(row["bbox_min_z"]) + 1.0 for row in rows]
    return {
        "component_count": len(rows),
        "component_volume_mm3": numeric_summary(rows, "volume_mm3"),
        "bbox_size_voxels": {
            "x": numeric_summary([{"value": value} for value in bbox_x], "value"),
            "y": numeric_summary([{"value": value} for value in bbox_y], "value"),
            "z": numeric_summary([{"value": value} for value in bbox_z], "value"),
        },
        "side_probability": probability_table(rows, "side"),
    }


def build_generation_condition_config(
    case_rows: list[dict[str, Any]],
    component_rows: list[dict[str, Any]],
    prior_bank: dict[str, Any],
) -> dict[str, Any]:
    positive_rows = [row for row in case_rows if float(row["lesion_volume_mm3"]) > 0]
    config: dict[str, Any] = {
        "schema_version": "1.0",
        "description": "Sampling configuration for lesion-conditioned generation.",
        "recommended_use": [
            "Sample pattern, volume_group, hemisphere, and lesion_number from this config.",
            "Use lesion_location_heatmap.nii.gz or lesion_location_heatmap.npy as the spatial probability prior.",
            "Use lesion_adc_* statistics as normalized ADC intensity priors, not raw physical ADC values.",
            "Avoid periventricular and white-matter conditions until matched tissue masks are available.",
        ],
        "source_files": {
            "case_features": "lesion_case_features.csv",
            "component_features": "lesion_component_features.csv",
            "prior_bank": "lesion_prior_bank.json",
            "location_heatmap_nifti": "lesion_location_heatmap.nii.gz",
            "location_heatmap_numpy": "lesion_location_heatmap.npy",
        },
        "thresholds": prior_bank.get("thresholds", {}),
        "global_sampling": {
            "volume_group_probability": probability_table(positive_rows, "volume_group"),
            "injury_severity_probability": probability_table(positive_rows, "injury_severity"),
            "pattern_probability": probability_table(positive_rows, "pattern"),
            "hemisphere_probability": probability_table(positive_rows, "hemisphere"),
            "lesion_volume_mm3": numeric_summary(positive_rows, "lesion_volume_mm3"),
            "lesion_number": numeric_summary(positive_rows, "lesion_number"),
            "slice_span_fraction": numeric_summary(positive_rows, "slice_span_fraction"),
            "lesion_fraction_of_brain_proxy": numeric_summary(positive_rows, "lesion_fraction_of_brain_proxy"),
            "lesion_adc_mean": numeric_summary(positive_rows, "lesion_adc_mean"),
            "lesion_adc_p50": numeric_summary(positive_rows, "lesion_adc_p50"),
            "lesion_adc_p95": numeric_summary(positive_rows, "lesion_adc_p95"),
        },
        "conditional_sampling": {},
        "component_shape_sampling": component_size_summary(component_rows),
    }

    conditional_keys = ("volume_group", "injury_severity", "pattern", "hemisphere")
    for key in conditional_keys:
        config["conditional_sampling"][key] = {}
        values = sorted({str(row[key]) for row in positive_rows if row.get(key) not in ("", "no_lesion")})
        for value in values:
            rows = [row for row in positive_rows if str(row.get(key)) == value]
            config["conditional_sampling"][key][value] = {
                "case_count": len(rows),
                "subject_ids": [row["subject_id"] for row in rows],
                "lesion_volume_mm3": numeric_summary(rows, "lesion_volume_mm3"),
                "lesion_number": numeric_summary(rows, "lesion_number"),
                "slice_span_fraction": numeric_summary(rows, "slice_span_fraction"),
                "hemisphere_probability": probability_table(rows, "hemisphere"),
                "pattern_probability": probability_table(rows, "pattern"),
                "lesion_adc_p50": numeric_summary(rows, "lesion_adc_p50"),
            }
    return config


def build_qc_rows(case_rows: list[dict[str, Any]], component_rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    qc_rows: list[dict[str, Any]] = []
    for row in case_rows:
        subject_id = row["subject_id"]
        volume_ml = float(row["lesion_volume_ml"])
        lesion_number = int(row["lesion_number"])
        raw_lesion_number = int(row["raw_lesion_number"])

        if volume_ml == 0:
            qc_rows.append(
                {
                    "level": "INFO",
                    "check": "empty_mask",
                    "subject_id": subject_id,
                    "value": volume_ml,
                    "message": "Empty lesion mask. Keep as no_lesion or exclude from positive lesion training.",
                }
            )
        if volume_ml >= args.qc_large_lesion_ml:
            qc_rows.append(
                {
                    "level": "WARN",
                    "check": "very_large_lesion",
                    "subject_id": subject_id,
                    "value": volume_ml,
                    "message": f"Lesion volume >= {args.qc_large_lesion_ml} ml; inspect before using as ordinary large lesion.",
                }
            )
        if lesion_number >= args.qc_high_lesion_number:
            qc_rows.append(
                {
                    "level": "WARN",
                    "check": "high_lesion_number",
                    "subject_id": subject_id,
                    "value": lesion_number,
                    "message": f"Filtered lesion number >= {args.qc_high_lesion_number}; may indicate fragmented multifocal mask.",
                }
            )
        if raw_lesion_number - lesion_number >= args.qc_component_drop_count:
            qc_rows.append(
                {
                    "level": "INFO",
                    "check": "many_small_components_filtered",
                    "subject_id": subject_id,
                    "value": raw_lesion_number - lesion_number,
                    "message": "Many tiny connected components were excluded from lesion_number.",
                }
            )
        if volume_ml >= args.qc_large_lesion_ml and lesion_number <= 1:
            qc_rows.append(
                {
                    "level": "REVIEW",
                    "check": "large_single_component",
                    "subject_id": subject_id,
                    "value": volume_ml,
                    "message": "Large lesion is one connected component; likely diffuse injury, but verify visually.",
                }
            )
        if float(row["lesion_volume_mm3"]) > 0 and row.get("lesion_adc_mean", "") in ("", None):
            qc_rows.append(
                {
                    "level": "WARN",
                    "check": "missing_lesion_intensity",
                    "subject_id": subject_id,
                    "value": "",
                    "message": "Positive lesion case has no lesion intensity statistics.",
                }
            )

    dropped_components = [
        row
        for row in component_rows
        if int(row.get("passes_min_volume_filter", 1)) == 0
    ]
    if dropped_components:
        qc_rows.append(
            {
                "level": "INFO",
                "check": "component_filter_summary",
                "subject_id": "ALL",
                "value": len(dropped_components),
                "message": f"Components smaller than {args.min_component_volume_mm3} mm3 are retained in component CSV but excluded from prior lesion_number.",
            }
        )
    return qc_rows


def write_qc_markdown(path: Path, qc_rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter(row["check"] for row in qc_rows)
    lines = [
        "# Step 6 QC Report",
        "",
        "This report lists cases that deserve attention before lesion-conditioned generation.",
        "",
        "## Thresholds",
        "",
        f"- very_large_lesion: >= {args.qc_large_lesion_ml} ml",
        f"- high_lesion_number: >= {args.qc_high_lesion_number}",
        f"- min_component_volume_mm3: {args.min_component_volume_mm3} mm3",
        "",
        "## Summary",
        "",
    ]
    if counts:
        for name, count in sorted(counts.items()):
            lines.append(f"- {name}: {count}")
    else:
        lines.append("- No QC flags.")

    lines.extend(["", "## Flagged Items", ""])
    for row in qc_rows:
        lines.append(f"- [{row['level']}] {row['check']} | subject={row['subject_id']} | value={row['value']} | {row['message']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def draw_projection_png(path: Path, heatmap: np.ndarray) -> None:
    if Image is None or ImageDraw is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    projections = [
        ("sagittal", np.max(heatmap, axis=0)),
        ("coronal", np.max(heatmap, axis=1)),
        ("axial", np.max(heatmap, axis=2)),
    ]
    panels = []
    for _, img in projections:
        arr = np.asarray(img, dtype=np.float32)
        if np.max(arr) > 0:
            arr = arr / np.max(arr)
        arr = np.uint8(np.clip(arr * 255, 0, 255))
        panels.append(Image.fromarray(arr.T[::-1, :], mode="L").resize((256, 256), resample=Image.Resampling.NEAREST).convert("RGB"))

    canvas = Image.new("RGB", (256 * 3, 286), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (title, _) in enumerate(projections):
        x = index * 256
        canvas.paste(panels[index], (x, 30))
        draw.text((x + 8, 8), title, fill=(0, 0, 0))
    canvas.save(path)


def draw_histogram_png(path: Path, values: list[float], title: str, x_label: str) -> None:
    if Image is None or ImageDraw is None or not values:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 760, 420
    margin_left, margin_bottom, margin_top, margin_right = 70, 70, 45, 25
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    values_arr = np.asarray(values, dtype=np.float64)
    counts, bins = np.histogram(values_arr, bins=min(20, max(5, int(math.sqrt(len(values_arr))))))
    max_count = max(int(counts.max()), 1)
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    draw.rectangle((margin_left, margin_top, margin_left + plot_w, margin_top + plot_h), outline=(0, 0, 0))
    for i, count in enumerate(counts):
        x0 = margin_left + int(i * plot_w / len(counts))
        x1 = margin_left + int((i + 1) * plot_w / len(counts)) - 2
        y1 = margin_top + plot_h
        y0 = y1 - int(count * plot_h / max_count)
        draw.rectangle((x0, y0, x1, y1), fill=(69, 130, 180), outline=(40, 80, 120))
    draw.text((margin_left, 15), title, fill=(0, 0, 0))
    draw.text((margin_left, height - 35), x_label, fill=(0, 0, 0))
    draw.text((10, margin_top), "count", fill=(0, 0, 0))
    draw.text((margin_left, height - 55), f"min={bins[0]:.3g}", fill=(0, 0, 0))
    draw.text((width - 150, height - 55), f"max={bins[-1]:.3g}", fill=(0, 0, 0))
    canvas.save(path)


def summarize(case_rows: list[dict[str, Any]], component_rows: list[dict[str, Any]], skipped: list[dict[str, str]]) -> dict[str, Any]:
    volumes = [float(row["lesion_volume_mm3"]) for row in case_rows]
    positive_volumes = [value for value in volumes if value > 0]
    lesion_numbers = [int(row["lesion_number"]) for row in case_rows]
    raw_lesion_numbers = [int(row["raw_lesion_number"]) for row in case_rows]
    filtered_components = [row for row in component_rows if int(row.get("passes_min_volume_filter", 1)) == 1]
    return {
        "case_count": len(case_rows),
        "positive_lesion_case_count": len(positive_volumes),
        "no_lesion_case_count": len(case_rows) - len(positive_volumes),
        "raw_component_count": len(component_rows),
        "filtered_component_count": len(filtered_components),
        "skipped_count": len(skipped),
        "skipped_cases": skipped,
        "lesion_volume_mm3": {
            "min": float(np.min(volumes)) if volumes else None,
            "p25": safe_quantile(volumes, 0.25),
            "median": safe_quantile(volumes, 0.50),
            "p75": safe_quantile(volumes, 0.75),
            "max": float(np.max(volumes)) if volumes else None,
        },
        "positive_lesion_volume_mm3": {
            "min": float(np.min(positive_volumes)) if positive_volumes else None,
            "p25": safe_quantile(positive_volumes, 0.25),
            "median": safe_quantile(positive_volumes, 0.50),
            "p75": safe_quantile(positive_volumes, 0.75),
            "max": float(np.max(positive_volumes)) if positive_volumes else None,
        },
        "lesion_number": {
            "min": int(np.min(lesion_numbers)) if lesion_numbers else None,
            "median": safe_quantile([float(x) for x in lesion_numbers], 0.50),
            "max": int(np.max(lesion_numbers)) if lesion_numbers else None,
        },
        "raw_lesion_number": {
            "min": int(np.min(raw_lesion_numbers)) if raw_lesion_numbers else None,
            "median": safe_quantile([float(x) for x in raw_lesion_numbers], 0.50),
            "max": int(np.max(raw_lesion_numbers)) if raw_lesion_numbers else None,
        },
        "hemisphere_distribution": dict(Counter(row["hemisphere"] for row in case_rows)),
        "pattern_distribution": dict(Counter(row.get("pattern", "") for row in case_rows)),
        "severity_distribution": dict(Counter(row.get("injury_severity", "") for row in case_rows)),
    }


def run(args: argparse.Namespace) -> None:
    data_root = args.data_root
    output_dir = args.output_dir
    cases = load_cases(data_root)
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        raise RuntimeError(f"No BONBID-HIE cases found under {data_root}")

    output_dir.mkdir(parents=True, exist_ok=True)
    case_rows: list[dict[str, Any]] = []
    component_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    heatmap_sum: np.ndarray | None = None
    heatmap_spacing = (1.0, 1.0, 1.0)

    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] {case.subject_id}")
        try:
            mask_volume = read_nifti(case.mask_path)
            mask_data = mask_volume.data
            image_data = None
            if case.image_path is not None and case.image_path.exists():
                image_data = read_nifti(case.image_path).data.astype(np.float32)
                if image_data.shape != mask_data.shape:
                    skipped.append({"subject_id": case.subject_id, "reason": "image/mask shape mismatch"})
                    image_data = None
            tissue_path = find_tissue_mask(args.tissue_mask_dir, case.subject_id)
            tissue_data = None
            if tissue_path is not None:
                tissue_data = read_nifti(tissue_path).data
                if tissue_data.shape != mask_data.shape:
                    skipped.append({"subject_id": case.subject_id, "reason": "tissue/mask shape mismatch"})
                    tissue_data = None

            case_row, comp_rows, binary_mask = make_case_row(
                case=case,
                mask=mask_data,
                spacing=mask_volume.spacing,
                image=image_data,
                tissue=tissue_data,
                ventricle_labels=args.ventricle_labels,
                white_matter_labels=args.white_matter_labels,
                connectivity=args.connectivity,
                min_component_volume_mm3=args.min_component_volume_mm3,
                bilateral_min_fraction=args.bilateral_min_fraction,
            )
            case_rows.append(case_row)
            component_rows.extend(comp_rows)
            if heatmap_sum is None:
                heatmap_sum = np.zeros(binary_mask.shape, dtype=np.float32)
                heatmap_spacing = mask_volume.spacing
            if heatmap_sum.shape == binary_mask.shape:
                heatmap_sum += binary_mask
            else:
                skipped.append({"subject_id": case.subject_id, "reason": "excluded from heatmap because shape differs"})
        except Exception as exc:  # noqa: BLE001
            skipped.append({"subject_id": case.subject_id, "reason": str(exc)})
            print(f"[skip] {case.subject_id}: {exc}", file=sys.stderr)

    prior_bank = build_prior_bank(case_rows, component_rows, args)
    generation_config = build_generation_condition_config(case_rows, component_rows, prior_bank)
    qc_rows = build_qc_rows(case_rows, component_rows, args)
    summary_payload = summarize(case_rows, component_rows, skipped)
    summary_payload["prior_thresholds"] = prior_bank["thresholds"]
    summary_payload["qc_flag_count"] = len(qc_rows)
    summary_payload["notes"] = [
        "Left/right is estimated from the x-axis midpoint after preprocessing.",
        "Brain fraction uses nonzero image voxels as a brain proxy.",
        "Pattern labels use lesion fraction, slice span, bilaterality, and filtered lesion number.",
        "Ventricle and white-matter metrics require a matched tissue mask directory and label IDs.",
    ]

    write_csv(output_dir / "lesion_case_features.csv", case_rows)
    write_csv(output_dir / "lesion_component_features.csv", component_rows)
    write_csv(output_dir / "qc_report.csv", qc_rows)
    write_json(output_dir / "lesion_prior_bank.json", prior_bank)
    write_json(output_dir / "generation_condition_config.json", generation_config)
    write_json(output_dir / "summary.json", summary_payload)
    write_qc_markdown(output_dir / "qc_report.md", qc_rows, args)

    if heatmap_sum is not None and case_rows:
        heatmap_prob = heatmap_sum / max(1, len(case_rows))
        np.save(output_dir / "lesion_location_heatmap.npy", heatmap_prob)
        write_nifti_float32(output_dir / "lesion_location_heatmap.nii.gz", heatmap_prob, heatmap_spacing)
        draw_projection_png(output_dir / "figures" / "lesion_location_heatmap_projection.png", heatmap_prob)

    draw_histogram_png(
        output_dir / "figures" / "lesion_volume_distribution.png",
        [float(row["lesion_volume_ml"]) for row in case_rows],
        "Lesion volume distribution",
        "lesion volume (ml)",
    )
    draw_histogram_png(
        output_dir / "figures" / "lesion_number_distribution.png",
        [float(row["lesion_number"]) for row in case_rows],
        "Lesion number distribution",
        "connected lesion count",
    )

    kept_components = sum(1 for row in component_rows if int(row.get("passes_min_volume_filter", 1)) == 1)
    print(f"[done] cases={len(case_rows)} raw_components={len(component_rows)} filtered_components={kept_components} output={output_dir}")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build BONBID-HIE lesion prior statistics and Lesion Prior Bank.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="Preprocessed BONBID-HIE root.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for CSV/JSON/heatmap outputs.")
    parser.add_argument("--tissue-mask-dir", type=Path, default=None, help="Optional matched tissue mask directory.")
    parser.add_argument("--ventricle-labels", type=parse_label_list, default=set(), help="Comma-separated ventricle labels in tissue masks.")
    parser.add_argument("--white-matter-labels", type=parse_label_list, default=set(), help="Comma-separated white-matter labels in tissue masks.")
    parser.add_argument("--connectivity", type=int, choices=(6, 18, 26), default=26, help="3D connected-component connectivity.")
    parser.add_argument("--small-quantile", type=float, default=0.33, help="Quantile used to define small lesions.")
    parser.add_argument("--large-quantile", type=float, default=0.67, help="Quantile used to define large lesions.")
    parser.add_argument(
        "--min-component-volume-mm3",
        type=float,
        default=10.0,
        help="Minimum connected-component volume used for lesion number and prior categories.",
    )
    parser.add_argument(
        "--bilateral-min-fraction",
        type=float,
        default=0.05,
        help="Minimum lesion voxel fraction required in each hemisphere to call a case bilateral.",
    )
    parser.add_argument(
        "--diffuse-min-lesion-fraction",
        type=float,
        default=0.03,
        help="Lesion/brain-proxy fraction threshold for diffuse pattern.",
    )
    parser.add_argument(
        "--diffuse-min-slice-span-fraction",
        type=float,
        default=0.35,
        help="Minimum z-slice span fraction used with bilaterality or lesion count for diffuse pattern.",
    )
    parser.add_argument(
        "--diffuse-min-lesion-number",
        type=int,
        default=10,
        help="Minimum filtered lesion count used with large broad lesions for diffuse pattern.",
    )
    parser.add_argument("--periventricular-mm", type=float, default=5.0, help="Distance threshold for periventricular lesions.")
    parser.add_argument("--qc-large-lesion-ml", type=float, default=100.0, help="QC threshold for very large lesion volume.")
    parser.add_argument("--qc-high-lesion-number", type=int, default=50, help="QC threshold for high filtered lesion number.")
    parser.add_argument(
        "--qc-component-drop-count",
        type=int,
        default=10,
        help="QC threshold for raw minus filtered connected component count.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional debug limit; 0 means all cases.")
    return parser


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    if not 0.0 < args.small_quantile < args.large_quantile < 1.0:
        raise ValueError("Expected 0 < --small-quantile < --large-quantile < 1")
    if args.min_component_volume_mm3 < 0:
        raise ValueError("Expected --min-component-volume-mm3 >= 0")
    if not 0.0 <= args.bilateral_min_fraction <= 0.5:
        raise ValueError("Expected 0 <= --bilateral-min-fraction <= 0.5")
    if not 0.0 <= args.diffuse_min_lesion_fraction <= 1.0:
        raise ValueError("Expected 0 <= --diffuse-min-lesion-fraction <= 1")
    if not 0.0 <= args.diffuse_min_slice_span_fraction <= 1.0:
        raise ValueError("Expected 0 <= --diffuse-min-slice-span-fraction <= 1")
    if args.diffuse_min_lesion_number < 1:
        raise ValueError("Expected --diffuse-min-lesion-number >= 1")
    if args.qc_large_lesion_ml < 0:
        raise ValueError("Expected --qc-large-lesion-ml >= 0")
    if args.qc_high_lesion_number < 1:
        raise ValueError("Expected --qc-high-lesion-number >= 1")
    if args.qc_component_drop_count < 1:
        raise ValueError("Expected --qc-component-drop-count >= 1")
    run(args)


if __name__ == "__main__":
    main()
