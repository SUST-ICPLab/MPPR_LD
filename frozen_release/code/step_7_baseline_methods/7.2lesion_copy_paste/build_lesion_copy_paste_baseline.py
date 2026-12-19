#!/usr/bin/env python
"""第 7.2 步：BONBID-HIE 病灶 copy-paste baseline。

本脚本把真实病例中的病灶 patch 粘贴到 pseudo-healthy target 图像中。
它会使用第六步得到的病灶先验来采样医学上更合理的病灶位置，并为每个
合成样本保存可复现的 copy-paste plan 和 QC 报告。

科研设计：
  - 病灶来自真实专家标注的 lesion mask；
  - target 图像中的原始病灶先用局部平滑背景替换，得到 pseudo-healthy target；
  - 粘贴中心优先从第六步的经验 lesion heatmap 中采样；
  - donor lesion 的强度会匹配 target 局部背景；
  - 病灶边界使用 soft alpha blending 融合；
  - 输出 mask 只包含新粘贴的病灶，不混入被移除的 target 原病灶。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

np = None
ndimage = None
nib = None


# 【需要二次检查路径 1】BONBID-HIE 预处理后数据根目录，里面应包含 metadata.csv、images、lesion_masks。
DEFAULT_DATA_ROOT = Path("data-new/BONBID_HIE")

# 【需要二次检查路径 2】第六步病灶先验输出目录，里面应包含 lesion_case_features.csv 等先验文件。
DEFAULT_STEP6_OUTPUT_DIR = Path("code/step_6_lesion_prior_modeling/outputs")

# 【需要二次检查路径 3】第 7.2 步输出目录；默认写到本脚本所在文件夹下的 outputs。
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


@dataclass
class Case:
    subject_id: str
    image_path: Path
    mask_path: Path
    split: str
    image_type: str
    volume_group: str
    injury_severity: str
    pattern: str
    hemisphere: str


@dataclass
class Component:
    subject_id: str
    component_id: int
    volume_mm3: float
    bbox_min: tuple[int, int, int]
    bbox_max: tuple[int, int, int]
    centroid: tuple[float, float, float]
    side: str
    volume_group: str
    injury_severity: str
    pattern: str


@dataclass
class CopyPastePlan:
    synthetic_id: str
    target_subject_id: str
    donor_subject_id: str
    donor_component_id: int
    seed: int
    paste_center: tuple[int, int, int]
    paste_start: tuple[int, int, int]
    paste_end: tuple[int, int, int]
    desired_volume_group: str
    desired_pattern: str
    desired_hemisphere: str
    intensity_scale: float
    intensity_shift: float
    alpha_sigma: float
    target_original_lesion_voxels: int
    donor_component_voxels: int
    placement_attempts: int
    used_heatmap: bool
    placement_mode: str


class PasteOverlapError(RuntimeError):
    """粘贴位置与 target 原始病灶重叠时抛出，用于触发重新采样。"""


def ensure_dependencies() -> None:
    global np, ndimage, nib
    missing = []
    try:
        import numpy as _np
    except ImportError:
        missing.append("numpy")
    try:
        from scipy import ndimage as _ndimage
    except ImportError:
        missing.append("scipy")
    try:
        import nibabel as _nib
    except ImportError:
        missing.append("nibabel")
    if missing:
        packages = " ".join(missing)
        raise RuntimeError(f"缺少依赖: {packages}。请先安装: pip install {packages}")
    np = _np
    ndimage = _ndimage
    nib = _nib


def normalize_path_text(path_text: str) -> str:
    return path_text.strip().strip('"').replace("\\", "/")


def resolve_path(path_text: str, data_root: Path) -> Path:
    path = Path(normalize_path_text(path_text))
    candidates = [path]
    if not path.is_absolute():
        candidates.extend([Path.cwd() / path, data_root / path, data_root.parent.parent / path])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return path


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_sanitize(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def json_sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_sanitize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_sanitize(v) for v in value]
    if isinstance(value, tuple):
        return [json_sanitize(v) for v in value]
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if np is not None and isinstance(value, np.integer):
        return int(value)
    if np is not None and isinstance(value, np.floating):
        return float(value)
    return value


def log(message: str, args: argparse.Namespace | None = None, *, level: str = "normal") -> None:
    if args is not None and args.quiet:
        return
    if level == "verbose" and (args is None or not args.verbose):
        return
    print(message, flush=True)


def parse_splits(split_text: str) -> set[str] | None:
    normalized = split_text.strip().lower()
    if normalized in {"all", "*"}:
        return None
    splits = {part.strip() for part in normalized.split(",") if part.strip()}
    if not splits:
        raise ValueError("--splits 必须是逗号分隔的列表，或者填写 all")
    return splits


def load_cases(data_root: Path, step6_output_dir: Path, include_no_lesion: bool, splits: set[str] | None) -> list[Case]:
    metadata_rows = read_csv(data_root / "metadata.csv")
    feature_rows = read_csv(step6_output_dir / "lesion_case_features.csv")
    features = {row["subject_id"]: row for row in feature_rows if row.get("subject_id")}
    cases: list[Case] = []

    for row in metadata_rows:
        subject_id = row.get("subject_id", "").strip()
        image_text = row.get("image_path", "").strip()
        mask_text = row.get("mask_path", "").strip()
        if not subject_id or not image_text or not mask_text:
            continue
        split = row.get("split", "").strip().lower()
        if splits is not None and split not in splits:
            continue
        feature = features.get(subject_id, {})
        volume_group = feature.get("volume_group", "")
        if volume_group == "no_lesion" and not include_no_lesion:
            continue
        image_path = resolve_path(image_text, data_root)
        mask_path = resolve_path(mask_text, data_root)
        if not image_path.exists() or not mask_path.exists():
            continue
        cases.append(
            Case(
                subject_id=subject_id,
                image_path=image_path,
                mask_path=mask_path,
                split=split,
                image_type=row.get("image_type", "").strip() or "ADC",
                volume_group=volume_group,
                injury_severity=feature.get("injury_severity", ""),
                pattern=feature.get("pattern", ""),
                hemisphere=feature.get("hemisphere", ""),
            )
        )
    return cases


def load_components(step6_output_dir: Path, cases: list[Case], min_component_volume_mm3: float) -> list[Component]:
    component_rows = read_csv(step6_output_dir / "lesion_component_features.csv")
    case_by_subject = {case.subject_id: case for case in cases}
    components: list[Component] = []
    for row in component_rows:
        subject_id = row.get("subject_id", "")
        case = case_by_subject.get(subject_id)
        if case is None:
            continue
        if int(row.get("passes_min_volume_filter", "1")) != 1:
            continue
        volume = float(row["volume_mm3"])
        if volume < min_component_volume_mm3:
            continue
        components.append(
            Component(
                subject_id=subject_id,
                component_id=int(row["component_id"]),
                volume_mm3=volume,
                bbox_min=(int(float(row["bbox_min_x"])), int(float(row["bbox_min_y"])), int(float(row["bbox_min_z"]))),
                bbox_max=(int(float(row["bbox_max_x"])), int(float(row["bbox_max_y"])), int(float(row["bbox_max_z"]))),
                centroid=(float(row["centroid_x"]), float(row["centroid_y"]), float(row["centroid_z"])),
                side=row.get("side", ""),
                volume_group=case.volume_group,
                injury_severity=case.injury_severity,
                pattern=case.pattern,
            )
        )
    return components


def load_generation_config(step6_output_dir: Path) -> dict[str, Any]:
    path = step6_output_dir / "generation_condition_config.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def weighted_choice(rng: random.Random, table: dict[str, Any], fallback: list[str]) -> str:
    items = []
    for name, payload in table.items():
        probability = float(payload.get("probability", 0.0)) if isinstance(payload, dict) else 0.0
        if probability > 0:
            items.append((name, probability))
    if not items:
        return rng.choice(fallback)
    total = sum(weight for _, weight in items)
    threshold = rng.random() * total
    cumulative = 0.0
    for name, weight in items:
        cumulative += weight
        if threshold <= cumulative:
            return name
    return items[-1][0]


def sample_condition(rng: random.Random, generation_config: dict[str, Any]) -> tuple[str, str, str]:
    global_sampling = generation_config.get("global_sampling", {})
    volume_group = weighted_choice(rng, global_sampling.get("volume_group_probability", {}), ["small", "medium", "large"])
    pattern = weighted_choice(rng, global_sampling.get("pattern_probability", {}), ["focal", "multifocal", "diffuse"])
    hemisphere = weighted_choice(rng, global_sampling.get("hemisphere_probability", {}), ["left", "right", "bilateral"])
    return volume_group, pattern, hemisphere


def choose_donor_component(
    rng: random.Random,
    components: list[Component],
    target_subject_id: str,
    desired_volume_group: str,
    desired_pattern: str,
    desired_hemisphere: str,
) -> Component:
    candidates = [component for component in components if component.subject_id != target_subject_id]
    group_candidates = [component for component in candidates if component.volume_group == desired_volume_group]
    if group_candidates:
        candidates = group_candidates
    pattern_candidates = [component for component in candidates if component.pattern == desired_pattern]
    if pattern_candidates:
        candidates = pattern_candidates
    side_candidates = [
        component
        for component in candidates
        if desired_hemisphere == "bilateral" or component.side in {desired_hemisphere, "midline"}
    ]
    if side_candidates:
        candidates = side_candidates
    if not candidates:
        raise RuntimeError("没有可用的 donor 病灶组件，无法进行 copy-paste。")

    # 使用 sqrt(volume) 加权：保留大病灶被抽到的机会，但避免它们像原始体积加权那样过度主导采样。
    weights = [math.sqrt(max(component.volume_mm3, 1.0)) for component in candidates]
    return rng.choices(candidates, weights=weights, k=1)[0]


def load_nifti(path: Path) -> tuple[Any, Any]:
    img = nib.load(str(path))
    return img, np.asarray(img.get_fdata(dtype=np.float32))


def save_nifti_like(data: Any, reference_img: Any, path: Path, dtype: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = reference_img.header.copy()
    img = nib.Nifti1Image(data.astype(dtype), reference_img.affine, header)
    img.set_data_dtype(dtype)
    nib.save(img, str(path))


def mask_binary(data: Any) -> Any:
    return (np.asarray(data) > 0.5).astype(np.uint8)


def remove_existing_lesion(image: Any, mask: Any, sigma: float) -> Any:
    base = image.astype(np.float32).copy()
    lesion = mask > 0
    if int(lesion.sum()) == 0:
        return base
    smoothed = ndimage.gaussian_filter(base, sigma=sigma)
    dilated = ndimage.binary_dilation(lesion, iterations=2)
    alpha = ndimage.gaussian_filter(lesion.astype(np.float32), sigma=1.25)
    alpha = np.clip(alpha, 0.0, 1.0)
    base[dilated] = (1.0 - alpha[dilated]) * base[dilated] + alpha[dilated] * smoothed[dilated]
    return base.astype(np.float32)


def component_mask_from_bbox(mask: Any, component: Component) -> Any:
    labeled, count = ndimage.label(mask > 0, structure=np.ones((3, 3, 3), dtype=np.uint8))
    if count == 0:
        raise RuntimeError(f"Donor {component.subject_id} 没有病灶组件。")

    objects = ndimage.find_objects(labeled)
    best_label = None
    best_distance = math.inf
    expected = np.asarray(component.centroid, dtype=np.float32)
    for label_index, obj in enumerate(objects, start=1):
        if obj is None:
            continue
        coords = np.argwhere(labeled[obj] == label_index)
        if coords.size == 0:
            continue
        offset = np.asarray([obj[0].start, obj[1].start, obj[2].start], dtype=np.float32)
        centroid = coords.mean(axis=0) + offset
        distance = float(np.linalg.norm(centroid - expected))
        if distance < best_distance:
            best_distance = distance
            best_label = label_index
    if best_label is None:
        raise RuntimeError(f"无法分离 donor 组件 {component.component_id}。")
    return (labeled == best_label).astype(np.uint8)


def bbox_with_margin(component_mask: Any, margin: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    coords = np.argwhere(component_mask > 0)
    if coords.size == 0:
        raise RuntimeError("不能裁剪空病灶组件。")
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0) + 1
    shape = np.asarray(component_mask.shape)
    mins = np.maximum(mins - margin, 0)
    maxs = np.minimum(maxs + margin, shape)
    return tuple(int(x) for x in mins), tuple(int(x) for x in maxs)


def crop(data: Any, start: tuple[int, int, int], end: tuple[int, int, int]) -> Any:
    return data[start[0] : end[0], start[1] : end[1], start[2] : end[2]]


def sample_center_from_heatmap(
    rng_np: Any,
    heatmap: Any | None,
    image_shape: tuple[int, int, int],
    patch_shape: tuple[int, int, int],
    desired_hemisphere: str,
) -> tuple[tuple[int, int, int], bool]:
    half = np.asarray(patch_shape) // 2
    lower = half
    upper = np.asarray(image_shape) - (np.asarray(patch_shape) - half)
    if np.any(upper <= lower):
        raise RuntimeError(f"Patch 形状 {patch_shape} 对当前图像形状 {image_shape} 来说过大。")

    valid = np.zeros(image_shape, dtype=bool)
    valid[lower[0] : upper[0], lower[1] : upper[1], lower[2] : upper[2]] = True
    if desired_hemisphere == "left":
        valid[image_shape[0] // 2 :, :, :] = False
    elif desired_hemisphere == "right":
        valid[: image_shape[0] // 2, :, :] = False

    if heatmap is not None and heatmap.shape == image_shape:
        weights = np.asarray(heatmap, dtype=np.float64) * valid
        weights[weights < 0] = 0
        if float(weights.sum()) > 0:
            flat = weights.ravel()
            idx = int(rng_np.choice(flat.size, p=flat / flat.sum()))
            return tuple(int(x) for x in np.unravel_index(idx, image_shape)), True

    valid_coords = np.argwhere(valid)
    if valid_coords.size == 0:
        raise RuntimeError("没有可用的合法粘贴中心。")
    index = int(rng_np.integers(0, len(valid_coords)))
    return tuple(int(x) for x in valid_coords[index]), False


def overlap_fraction_for_center(
    target_original_mask: Any,
    donor_mask_patch: Any,
    center: tuple[int, int, int],
) -> float:
    start, end = insertion_slices(center, donor_mask_patch.shape)
    target_mask_region = target_original_mask[start[0] : end[0], start[1] : end[1], start[2] : end[2]]
    if target_mask_region.shape != donor_mask_patch.shape:
        return 1.0
    overlap_voxels = int(((donor_mask_patch > 0) & (target_mask_region > 0)).sum())
    donor_voxels = max(1, int((donor_mask_patch > 0).sum()))
    return overlap_voxels / donor_voxels


def choose_min_overlap_center(
    rng_np: Any,
    target_original_mask: Any,
    donor_mask_patch: Any,
    heatmap: Any | None,
    image_shape: tuple[int, int, int],
    desired_hemisphere: str,
    candidate_count: int,
) -> tuple[tuple[int, int, int], bool, float]:
    best_center: tuple[int, int, int] | None = None
    best_used_heatmap = False
    best_overlap = math.inf
    tries = max(1, candidate_count)
    for i in range(tries):
        candidate_heatmap = heatmap if i < tries // 2 else None
        center, used_heatmap = sample_center_from_heatmap(
            rng_np,
            candidate_heatmap,
            image_shape,
            donor_mask_patch.shape,
            desired_hemisphere,
        )
        overlap = overlap_fraction_for_center(target_original_mask, donor_mask_patch, center)
        if overlap < best_overlap:
            best_center = center
            best_used_heatmap = used_heatmap
            best_overlap = overlap
            if overlap <= 0:
                break
    if best_center is None:
        raise RuntimeError("没有可用的 fallback 粘贴中心。")
    return best_center, best_used_heatmap, best_overlap


def insertion_slices(
    center: tuple[int, int, int],
    patch_shape: tuple[int, int, int],
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    half = np.asarray(patch_shape) // 2
    start = np.asarray(center) - half
    end = start + np.asarray(patch_shape)
    return tuple(int(x) for x in start), tuple(int(x) for x in end)


def local_shell(mask: Any, iterations_inner: int = 1, iterations_outer: int = 5) -> Any:
    lesion = mask > 0
    outer = ndimage.binary_dilation(lesion, iterations=iterations_outer)
    inner = ndimage.binary_dilation(lesion, iterations=iterations_inner)
    return outer & ~inner


def robust_stats(values: Any) -> tuple[float, float]:
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 1.0
    mean = float(np.mean(values))
    std = float(np.std(values))
    if std < 1e-6 or not math.isfinite(std):
        std = 1.0
    return mean, std


def match_patch_intensity(
    donor_patch: Any,
    donor_mask_patch: Any,
    target_region: Any,
    target_mask_patch: Any,
    preserve_contrast: float,
) -> tuple[Any, float, float]:
    shell = local_shell(donor_mask_patch)
    donor_shell = shell
    target_shell = shell & ~(target_mask_patch > 0)
    if int(target_shell.sum()) < 16:
        target_shell = (donor_mask_patch == 0) & ~(target_mask_patch > 0)
    if int(donor_shell.sum()) < 16:
        donor_shell = donor_mask_patch == 0

    donor_bg_mean, donor_bg_std = robust_stats(donor_patch[donor_shell])
    target_bg_mean, target_bg_std = robust_stats(target_region[target_shell])
    scale = (target_bg_std / donor_bg_std) * preserve_contrast
    shift = target_bg_mean - donor_bg_mean * scale
    matched = donor_patch * scale + shift
    return matched.astype(np.float32), float(scale), float(shift)


def paste_patch(
    target_base: Any,
    target_original_mask: Any,
    donor_patch: Any,
    donor_mask_patch: Any,
    center: tuple[int, int, int],
    alpha_sigma: float,
    preserve_contrast: float,
    allow_overlap: bool,
) -> tuple[Any, Any, tuple[int, int, int], tuple[int, int, int], float, float, float]:
    patch_shape = donor_mask_patch.shape
    start, end = insertion_slices(center, patch_shape)
    target_region = target_base[start[0] : end[0], start[1] : end[1], start[2] : end[2]]
    target_mask_region = target_original_mask[start[0] : end[0], start[1] : end[1], start[2] : end[2]]
    if target_region.shape != patch_shape:
        raise RuntimeError("粘贴区域切片形状与 patch 形状不一致。")

    overlap_voxels = int(((donor_mask_patch > 0) & (target_mask_region > 0)).sum())
    donor_voxels = max(1, int((donor_mask_patch > 0).sum()))
    overlap_fraction = overlap_voxels / donor_voxels
    if overlap_fraction > 0 and not allow_overlap:
        raise PasteOverlapError("粘贴位置与 target 原始病灶重叠。")

    matched_patch, intensity_scale, intensity_shift = match_patch_intensity(
        donor_patch,
        donor_mask_patch,
        target_region,
        target_mask_region,
        preserve_contrast,
    )
    alpha = ndimage.gaussian_filter(donor_mask_patch.astype(np.float32), sigma=alpha_sigma)
    alpha = np.clip(alpha, 0.0, 1.0)

    synthetic = target_base.copy()
    synthetic_region = (1.0 - alpha) * target_region + alpha * matched_patch
    synthetic[start[0] : end[0], start[1] : end[1], start[2] : end[2]] = synthetic_region

    synthetic_mask = np.zeros(target_base.shape, dtype=np.uint8)
    synthetic_mask[start[0] : end[0], start[1] : end[1], start[2] : end[2]] = donor_mask_patch.astype(np.uint8)
    return synthetic.astype(np.float32), synthetic_mask, start, end, intensity_scale, intensity_shift, overlap_fraction


def finite_stats(values: Any) -> dict[str, float]:
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"mean": math.nan, "std": math.nan, "p01": math.nan, "p50": math.nan, "p99": math.nan}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "p01": float(np.percentile(values, 1)),
        "p50": float(np.percentile(values, 50)),
        "p99": float(np.percentile(values, 99)),
    }


def component_count(mask: Any) -> int:
    _, count = ndimage.label(mask > 0, structure=np.ones((3, 3, 3), dtype=np.uint8))
    return int(count)


def compute_qc_metrics(image: Any, mask: Any) -> dict[str, Any]:
    body = np.isfinite(image)
    stats = finite_stats(image[body])
    labels = sorted(int(x) for x in np.unique(mask))
    lesion_values = image[mask > 0]
    lesion_stats = finite_stats(lesion_values)
    return {
        "finite_ratio": float(np.isfinite(image).mean()),
        "image_mean": stats["mean"],
        "image_std": stats["std"],
        "image_p01": stats["p01"],
        "image_p99": stats["p99"],
        "mask_unique_labels": "|".join(str(x) for x in labels),
        "mask_is_binary": int(set(labels).issubset({0, 1})),
        "lesion_voxels": int((mask > 0).sum()),
        "lesion_components": component_count(mask),
        "lesion_intensity_mean": lesion_stats["mean"],
        "lesion_intensity_std": lesion_stats["std"],
    }


def stable_int(text: str) -> int:
    value = 0
    for char in text:
        value = (value * 131 + ord(char)) % 1_000_000_007
    return value


def plan_to_row(plan: CopyPastePlan) -> dict[str, Any]:
    return {
        "synthetic_id": plan.synthetic_id,
        "target_subject_id": plan.target_subject_id,
        "donor_subject_id": plan.donor_subject_id,
        "donor_component_id": plan.donor_component_id,
        "seed": plan.seed,
        "paste_center": "x".join(str(x) for x in plan.paste_center),
        "paste_start": "x".join(str(x) for x in plan.paste_start),
        "paste_end": "x".join(str(x) for x in plan.paste_end),
        "desired_volume_group": plan.desired_volume_group,
        "desired_pattern": plan.desired_pattern,
        "desired_hemisphere": plan.desired_hemisphere,
        "intensity_scale": plan.intensity_scale,
        "intensity_shift": plan.intensity_shift,
        "alpha_sigma": plan.alpha_sigma,
        "target_original_lesion_voxels": plan.target_original_lesion_voxels,
        "donor_component_voxels": plan.donor_component_voxels,
        "placement_attempts": plan.placement_attempts,
        "used_heatmap": int(plan.used_heatmap),
        "placement_mode": plan.placement_mode,
    }


def qc_row(
    plan: CopyPastePlan,
    synthetic_image_path: Path,
    synthetic_mask_path: Path,
    target_metrics: dict[str, Any],
    synthetic_metrics: dict[str, Any],
    overlap_fraction: float,
    args: argparse.Namespace,
) -> dict[str, Any]:
    donor_voxels = max(1, int(plan.donor_component_voxels))
    lesion_ratio = synthetic_metrics["lesion_voxels"] / donor_voxels
    target_std = float(target_metrics["image_std"])
    synthetic_std = float(synthetic_metrics["image_std"])
    std_ratio = synthetic_std / target_std if target_std > 1e-8 else math.nan

    issues = []
    if synthetic_metrics["finite_ratio"] < args.min_finite_ratio:
        issues.append("nonfinite_image_values")
    if not synthetic_metrics["mask_is_binary"]:
        issues.append("mask_not_binary")
    if synthetic_metrics["lesion_voxels"] <= 0:
        issues.append("empty_synthetic_mask")
    if lesion_ratio < args.min_pasted_volume_ratio or lesion_ratio > args.max_pasted_volume_ratio:
        issues.append("pasted_volume_ratio_out_of_range")
    if math.isfinite(std_ratio) and (std_ratio < args.min_image_std_ratio or std_ratio > args.max_image_std_ratio):
        issues.append("image_std_ratio_out_of_range")
    max_allowed_overlap = args.max_original_lesion_overlap
    if plan.placement_mode == "relaxed_overlap_fallback":
        max_allowed_overlap = max(max_allowed_overlap, args.fallback_max_original_lesion_overlap)
    if overlap_fraction > max_allowed_overlap:
        issues.append("overlaps_removed_target_lesion")

    return {
        "synthetic_id": plan.synthetic_id,
        "target_subject_id": plan.target_subject_id,
        "donor_subject_id": plan.donor_subject_id,
        "donor_component_id": plan.donor_component_id,
        "image_path": str(synthetic_image_path).replace("\\", "/"),
        "mask_path": str(synthetic_mask_path).replace("\\", "/"),
        "donor_component_voxels": plan.donor_component_voxels,
        "synthetic_lesion_voxels": synthetic_metrics["lesion_voxels"],
        "pasted_volume_ratio": lesion_ratio,
        "synthetic_lesion_components": synthetic_metrics["lesion_components"],
        "target_image_std": target_metrics["image_std"],
        "synthetic_image_std": synthetic_metrics["image_std"],
        "image_std_ratio": std_ratio,
        "finite_ratio": synthetic_metrics["finite_ratio"],
        "mask_unique_labels": synthetic_metrics["mask_unique_labels"],
        "original_lesion_overlap_fraction": overlap_fraction,
        "max_allowed_original_lesion_overlap": max_allowed_overlap,
        "placement_attempts": plan.placement_attempts,
        "used_heatmap": int(plan.used_heatmap),
        "placement_mode": plan.placement_mode,
        "qc_pass": int(not issues),
        "qc_issues": ";".join(issues),
    }


def metadata_row(case: Case, plan: CopyPastePlan, image_path: Path, mask_path: Path) -> dict[str, Any]:
    return {
        "dataset": "BONBID_HIE",
        "subject_id": plan.synthetic_id,
        "source_subject_id": case.subject_id,
        "donor_subject_id": plan.donor_subject_id,
        "donor_component_id": plan.donor_component_id,
        "split": case.split,
        "image_path": str(image_path).replace("\\", "/"),
        "mask_path": str(mask_path).replace("\\", "/"),
        "image_type": case.image_type,
        "mask_type": "lesion",
        "augmentation": "lesion_copy_paste",
        "volume_group": plan.desired_volume_group,
        "pattern": plan.desired_pattern,
        "hemisphere": plan.desired_hemisphere,
    }


def load_heatmap(path: Path) -> Any | None:
    if not path.exists():
        return None
    heatmap = np.load(path).astype(np.float32)
    if float(heatmap.sum()) <= 0:
        return None
    return heatmap


def validate_input_paths(args: argparse.Namespace) -> None:
    """运行前检查需要用户传入或确认的关键路径。"""
    required_paths = {
        "data_root": args.data_root,
        "metadata_csv": args.data_root / "metadata.csv",
        "step6_output_dir": args.step6_output_dir,
        "lesion_case_features": args.step6_output_dir / "lesion_case_features.csv",
        "lesion_component_features": args.step6_output_dir / "lesion_component_features.csv",
        "generation_condition_config": args.step6_output_dir / "generation_condition_config.json",
        "lesion_location_heatmap": args.step6_output_dir / "lesion_location_heatmap.npy",
    }
    missing = [f"{name}={path}" for name, path in required_paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError("以下关键输入路径不存在，请先二次检查路径参数：\n" + "\n".join(missing))


def append_failure_row(
    qc_rows: list[dict[str, Any]],
    case: Case,
    sample_index: int,
    exc: Exception,
) -> None:
    qc_rows.append(
        {
            "synthetic_id": f"{case.subject_id}_cp{sample_index:04d}",
            "target_subject_id": case.subject_id,
            "donor_subject_id": "",
            "donor_component_id": "",
            "image_path": "",
            "mask_path": "",
            "donor_component_voxels": "",
            "synthetic_lesion_voxels": "",
            "pasted_volume_ratio": "",
            "synthetic_lesion_components": "",
            "target_image_std": "",
            "synthetic_image_std": "",
            "image_std_ratio": "",
            "finite_ratio": "",
            "mask_unique_labels": "",
            "original_lesion_overlap_fraction": "",
            "max_allowed_original_lesion_overlap": "",
            "placement_attempts": "",
            "used_heatmap": "",
            "placement_mode": "failed",
            "qc_pass": 0,
            "qc_issues": f"exception:{exc}",
        }
    )


def build_one_sample(
    sample_index: int,
    target_case: Case,
    cases_by_subject: dict[str, Case],
    components: list[Component],
    generation_config: dict[str, Any],
    heatmap: Any | None,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    seed = args.seed + sample_index * 10007 + stable_int(target_case.subject_id)
    rng = random.Random(seed)
    rng_np = np.random.default_rng(seed)
    log(
        f"[sample {sample_index}] target={target_case.subject_id} split={target_case.split} seed={seed}",
        args,
        level="verbose",
    )
    desired_volume_group, desired_pattern, desired_hemisphere = sample_condition(rng, generation_config)
    log(
        "[stage] condition "
        f"volume={desired_volume_group} pattern={desired_pattern} hemisphere={desired_hemisphere}",
        args,
        level="verbose",
    )
    donor_component = choose_donor_component(
        rng,
        components,
        target_case.subject_id,
        desired_volume_group,
        desired_pattern,
        desired_hemisphere,
    )
    donor_case = cases_by_subject[donor_component.subject_id]
    log(
        f"[stage] donor subject={donor_case.subject_id} component={donor_component.component_id} "
        f"volume_mm3={donor_component.volume_mm3:.1f}",
        args,
        level="verbose",
    )

    log("[stage] load target and build pseudo-healthy image", args, level="verbose")
    target_img, target_image = load_nifti(target_case.image_path)
    _, target_mask_data = load_nifti(target_case.mask_path)
    target_mask = mask_binary(target_mask_data)
    target_base = remove_existing_lesion(target_image, target_mask, sigma=args.pseudo_healthy_sigma)
    target_metrics = compute_qc_metrics(target_base, np.zeros_like(target_mask, dtype=np.uint8))

    log("[stage] load donor and crop lesion patch", args, level="verbose")
    donor_img, donor_image = load_nifti(donor_case.image_path)
    _, donor_mask_data = load_nifti(donor_case.mask_path)
    donor_mask = mask_binary(donor_mask_data)
    single_component_mask = component_mask_from_bbox(donor_mask, donor_component)
    crop_start, crop_end = bbox_with_margin(single_component_mask, args.patch_margin)
    donor_patch = crop(donor_image, crop_start, crop_end)
    donor_mask_patch = crop(single_component_mask, crop_start, crop_end)

    if args.shape_jitter and rng.random() < args.shape_jitter_prob:
        if rng.random() < 0.5:
            donor_mask_patch = ndimage.binary_dilation(donor_mask_patch > 0, iterations=1).astype(np.uint8)
        else:
            eroded = ndimage.binary_erosion(donor_mask_patch > 0, iterations=1)
            if int(eroded.sum()) > 0:
                donor_mask_patch = eroded.astype(np.uint8)

    last_error: Exception | None = None
    used_heatmap = False
    placement_mode = "strict_no_overlap"
    for attempt in range(1, args.max_center_sampling_tries + 1):
        center, used_heatmap_for_attempt = sample_center_from_heatmap(
            rng_np,
            heatmap,
            target_base.shape,
            donor_mask_patch.shape,
            desired_hemisphere,
        )
        used_heatmap = used_heatmap or used_heatmap_for_attempt
        try:
            (
                synthetic_image,
                synthetic_mask,
                paste_start,
                paste_end,
                intensity_scale,
                intensity_shift,
                overlap_fraction,
            ) = paste_patch(
                target_base,
                target_mask,
                donor_patch,
                donor_mask_patch,
                center,
                args.alpha_sigma,
                args.preserve_contrast,
                args.allow_target_lesion_overlap,
            )
            break
        except PasteOverlapError as exc:
            last_error = exc
    else:
        if not args.use_relaxed_overlap_fallback:
            raise RuntimeError(
                f"尝试 {args.max_center_sampling_tries} 次后仍未找到不重叠的粘贴位置；"
                f"最后一次错误={last_error}"
            )
        center, used_heatmap_for_attempt, best_overlap = choose_min_overlap_center(
            rng_np,
            target_mask,
            donor_mask_patch,
            heatmap,
            target_base.shape,
            desired_hemisphere,
            args.fallback_center_candidates,
        )
        used_heatmap = used_heatmap or used_heatmap_for_attempt
        placement_mode = "relaxed_overlap_fallback"
        attempt = args.max_center_sampling_tries + args.fallback_center_candidates
        log(
            "[stage] strict placement failed; using relaxed-overlap fallback "
            f"center={center} best_overlap={best_overlap:.6f}",
            args,
            level="verbose",
        )
        (
            synthetic_image,
            synthetic_mask,
            paste_start,
            paste_end,
            intensity_scale,
            intensity_shift,
            overlap_fraction,
        ) = paste_patch(
            target_base,
            target_mask,
            donor_patch,
            donor_mask_patch,
            center,
            args.alpha_sigma,
            args.preserve_contrast,
            True,
        )
    log(
        f"[stage] paste center={center} attempts={attempt} "
        f"used_heatmap={int(used_heatmap)} mode={placement_mode}",
        args,
        level="verbose",
    )

    synthetic_id = f"{target_case.subject_id}_cp{sample_index:04d}"
    image_path = args.output_dir / "images" / f"{synthetic_id}.nii.gz"
    mask_path = args.output_dir / "lesion_masks" / f"{synthetic_id}_lesion.nii.gz"
    if not args.dry_run:
        save_nifti_like(synthetic_image, target_img, image_path, np.float32)
        save_nifti_like(synthetic_mask, target_img, mask_path, np.uint8)

    plan = CopyPastePlan(
        synthetic_id=synthetic_id,
        target_subject_id=target_case.subject_id,
        donor_subject_id=donor_case.subject_id,
        donor_component_id=donor_component.component_id,
        seed=seed,
        paste_center=center,
        paste_start=paste_start,
        paste_end=paste_end,
        desired_volume_group=desired_volume_group,
        desired_pattern=desired_pattern,
        desired_hemisphere=desired_hemisphere,
        intensity_scale=intensity_scale,
        intensity_shift=intensity_shift,
        alpha_sigma=args.alpha_sigma,
        target_original_lesion_voxels=int(target_mask.sum()),
        donor_component_voxels=int(donor_mask_patch.sum()),
        placement_attempts=attempt,
        used_heatmap=used_heatmap,
        placement_mode=placement_mode,
    )
    synthetic_metrics = compute_qc_metrics(synthetic_image, synthetic_mask)
    qc = qc_row(plan, image_path, mask_path, target_metrics, synthetic_metrics, overlap_fraction, args)
    log(
        f"[qc] synthetic={synthetic_id} pass={qc['qc_pass']} "
        f"issues={qc['qc_issues'] or 'none'} lesion_voxels={qc['synthetic_lesion_voxels']}",
        args,
        level="verbose",
    )
    return (
        metadata_row(target_case, plan, image_path, mask_path),
        plan_to_row(plan),
        qc,
    )


def summarize_qc(qc_rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(qc_rows)
    passed = sum(int(row["qc_pass"]) for row in qc_rows)
    used_heatmap = sum(int(row.get("used_heatmap", 0) or 0) for row in qc_rows)
    issue_counts: dict[str, int] = {}
    for row in qc_rows:
        for issue in str(row["qc_issues"]).split(";"):
            if issue:
                issue_counts[issue] = issue_counts.get(issue, 0) + 1
    return {
        "total_synthetic_samples": total,
        "qc_pass": passed,
        "qc_fail": total - passed,
        "used_heatmap_samples": used_heatmap,
        "issue_counts": issue_counts,
    }


def write_qc_markdown(path: Path, qc_rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    summary = summarize_qc(qc_rows)
    lines = [
        "# 病灶 Copy-Paste QC 报告",
        "",
        "本报告用于检查 copy-paste 合成病灶样本是否适合作为 baseline 数据。",
        "",
        "## QC 阈值",
        "",
        f"- pasted_volume_ratio: {args.min_pasted_volume_ratio} to {args.max_pasted_volume_ratio}",
        f"- image_std_ratio: {args.min_image_std_ratio} to {args.max_image_std_ratio}",
        f"- max_original_lesion_overlap: {args.max_original_lesion_overlap}",
        f"- finite_ratio >= {args.min_finite_ratio}",
        "",
        "## 汇总",
        "",
        f"- total_synthetic_samples: {summary['total_synthetic_samples']}",
        f"- qc_pass: {summary['qc_pass']}",
        f"- qc_fail: {summary['qc_fail']}",
        f"- used_heatmap_samples: {summary['used_heatmap_samples']}",
        "",
        "## 问题计数",
        "",
    ]
    if summary["issue_counts"]:
        for issue, count in sorted(summary["issue_counts"].items()):
            lines.append(f"- {issue}: {count}")
    else:
        lines.append("- 没有 QC 问题。")
    lines.extend(["", "## 失败样本", ""])
    failed = [row for row in qc_rows if not int(row["qc_pass"])]
    if not failed:
        lines.append("- 无")
    for row in failed:
        volume_ratio = row.get("pasted_volume_ratio", "")
        if volume_ratio != "":
            volume_ratio_text = f"{float(volume_ratio):.3f}"
        else:
            volume_ratio_text = "NA"
        lines.append(
            f"- synthetic={row['synthetic_id']} target={row['target_subject_id']} donor={row['donor_subject_id']} "
            f"component={row['donor_component_id']} issues={row['qc_issues']} "
            f"volume_ratio={volume_ratio_text}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    ensure_dependencies()
    validate_input_paths(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log(f"[init] data_root={args.data_root}", args)
    log(f"[init] step6_output_dir={args.step6_output_dir}", args)
    log(f"[init] output_dir={args.output_dir}", args)
    split_filter = parse_splits(args.splits)
    log(f"[init] splits={'all' if split_filter is None else ','.join(sorted(split_filter))}", args)
    cases = load_cases(args.data_root, args.step6_output_dir, args.include_no_lesion, split_filter)
    if args.limit_cases > 0:
        cases = cases[: args.limit_cases]
    if not cases:
        raise RuntimeError("没有找到可用的 target case，无法进行 lesion copy-paste。")
    components = load_components(args.step6_output_dir, cases, args.min_component_volume_mm3)
    if not components:
        raise RuntimeError("没有找到可用的 donor 病灶组件，无法进行 lesion copy-paste。")
    cases_by_subject = {case.subject_id: case for case in cases}
    generation_config = load_generation_config(args.step6_output_dir)
    heatmap = load_heatmap(args.step6_output_dir / "lesion_location_heatmap.npy")
    if heatmap is None:
        log("[warn] lesion_location_heatmap.npy unavailable or empty; falling back to uniform valid sampling", args)
    else:
        log("[init] lesion location heatmap loaded", args)

    metadata_rows = []
    plan_rows = []
    qc_rows = []
    sample_index = 1
    total_samples = len(cases) * args.samples_per_case
    log(f"[init] target_cases={len(cases)} total_samples={total_samples}", args)
    completed = 0
    for case in cases:
        log(f"[cases] target={case.subject_id} split={case.split}", args)
        for _ in range(args.samples_per_case):
            try:
                metadata, plan, qc = build_one_sample(
                    sample_index,
                    case,
                    cases_by_subject,
                    components,
                    generation_config,
                    heatmap,
                    args,
                )
                metadata_rows.append(metadata)
                plan_rows.append(plan)
                qc_rows.append(qc)
                completed += 1
                log(
                    f"[progress] {completed}/{total_samples} synthetic={metadata['subject_id']} pass={qc['qc_pass']}",
                    args,
                )
            except Exception as exc:
                append_failure_row(qc_rows, case, sample_index, exc)
                completed += 1
                log(f"[progress] {completed}/{total_samples} synthetic={case.subject_id}_cp{sample_index:04d} failed", args)
                log(f"[warn] sample={sample_index} target={case.subject_id} error={exc}", args, level="verbose")
            sample_index += 1

    write_csv(args.output_dir / "synthetic_metadata.csv", metadata_rows)
    write_csv(args.output_dir / "copy_paste_plan.csv", plan_rows)
    write_csv(args.output_dir / "qc_synthetic_cases.csv", qc_rows)
    write_json(args.output_dir / "qc_summary.json", summarize_qc(qc_rows))
    write_qc_markdown(args.output_dir / "qc_report.md", qc_rows, args)
    write_json(
        args.output_dir / "run_config.json",
        {
            "data_root": str(args.data_root),
            "step6_output_dir": str(args.step6_output_dir),
            "splits": "all" if split_filter is None else sorted(split_filter),
            "samples_per_case": args.samples_per_case,
            "seed": args.seed,
            "pseudo_healthy_sigma": args.pseudo_healthy_sigma,
            "alpha_sigma": args.alpha_sigma,
            "preserve_contrast": args.preserve_contrast,
            "min_component_volume_mm3": args.min_component_volume_mm3,
            "shape_jitter": args.shape_jitter,
            "shape_jitter_prob": args.shape_jitter_prob,
            "allow_target_lesion_overlap": args.allow_target_lesion_overlap,
            "max_center_sampling_tries": args.max_center_sampling_tries,
            "use_relaxed_overlap_fallback": args.use_relaxed_overlap_fallback,
            "fallback_center_candidates": args.fallback_center_candidates,
            "fallback_max_original_lesion_overlap": args.fallback_max_original_lesion_overlap,
        },
    )
    log(
        f"[done] target_cases={len(cases)} synthetic_samples={len(metadata_rows)} "
        f"qc_pass={sum(int(row['qc_pass']) for row in qc_rows)} output={args.output_dir}",
        args,
    )


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="第 7.2 步：病灶 copy-paste 合成 baseline。")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="【需要二次检查路径】预处理后的 BONBID-HIE 数据根目录，应包含 metadata.csv、images、lesion_masks。",
    )
    parser.add_argument(
        "--step6-output-dir",
        type=Path,
        default=DEFAULT_STEP6_OUTPUT_DIR,
        help="【需要二次检查路径】第六步病灶先验输出目录，应包含 lesion_case_features.csv、lesion_component_features.csv、generation_condition_config.json、lesion_location_heatmap.npy。",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="【需要二次检查路径】第 7.2 步合成结果输出目录。",
    )
    parser.add_argument("--samples-per-case", type=int, default=1, help="每个 target case 生成的合成样本数。")
    parser.add_argument("--seed", type=int, default=20260616, help="随机种子，用于保证结果可复现。")
    parser.add_argument("--limit-cases", type=int, default=0, help="只处理前 N 个病例；0 表示不限制。")
    parser.add_argument("--dry-run", action="store_true", help="只生成表格和 QC 逻辑，不写出 NIfTI 图像。")
    parser.add_argument("--include-no-lesion", action="store_true", help="允许使用 no_lesion case 作为 target。")
    parser.add_argument("--splits", type=str, default="train", help="使用哪些 split，默认 train；可写 train,val 或 all。")
    parser.add_argument("--verbose", action="store_true", help="输出每个样本的详细阶段进度。")
    parser.add_argument("--quiet", action="store_true", help="关闭进度提示。")

    parser.add_argument("--min-component-volume-mm3", type=float, default=10.0, help="donor 病灶组件的最小体积阈值。")
    parser.add_argument("--patch-margin", type=int, default=8, help="裁剪 donor lesion patch 时在 bbox 周围保留的边界体素数。")
    parser.add_argument("--pseudo-healthy-sigma", type=float, default=4.0, help="生成 pseudo-healthy target 时使用的高斯平滑 sigma。")
    parser.add_argument("--alpha-sigma", type=float, default=1.25, help="病灶边缘 alpha blending 的高斯平滑 sigma。")
    parser.add_argument("--preserve-contrast", type=float, default=1.0, help="强度匹配后的对比度保留系数。")
    parser.add_argument("--allow-target-lesion-overlap", action="store_true", help="允许新粘贴病灶与 target 原始病灶位置重叠；默认不允许。")
    parser.add_argument("--max-center-sampling-tries", type=int, default=200, help="寻找合法粘贴中心的最大重试次数。")
    parser.add_argument(
        "--use-relaxed-overlap-fallback",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fallback to the minimum-overlap valid location when strict no-overlap placement fails. Disabled by default for the strict baseline.",
    )
    parser.add_argument(
        "--fallback-center-candidates",
        type=int,
        default=2000,
        help="Number of candidate centers sampled when relaxed-overlap fallback is needed.",
    )
    parser.add_argument(
        "--fallback-max-original-lesion-overlap",
        type=float,
        default=0.0,
        help="QC overlap allowance for samples created by relaxed-overlap fallback. Keep 0.0 for the strict baseline.",
    )
    parser.add_argument("--shape-jitter", action="store_true", help="启用轻微形态扰动，作为可选敏感性实验。")
    parser.add_argument("--shape-jitter-prob", type=float, default=0.25, help="启用 shape_jitter 后，每个样本实际扰动的概率。")

    parser.add_argument("--min-pasted-volume-ratio", type=float, default=0.50, help="QC：合成 mask 体素数 / donor mask 体素数的最小允许值。")
    parser.add_argument("--max-pasted-volume-ratio", type=float, default=1.75, help="QC：合成 mask 体素数 / donor mask 体素数的最大允许值。")
    parser.add_argument("--min-image-std-ratio", type=float, default=0.35, help="QC：合成图像 std / target 图像 std 的最小允许值。")
    parser.add_argument("--max-image-std-ratio", type=float, default=3.00, help="QC：合成图像 std / target 图像 std 的最大允许值。")
    parser.add_argument("--max-original-lesion-overlap", type=float, default=0.0, help="QC：允许新病灶与 target 原始病灶重叠的最大比例。")
    parser.add_argument("--min-finite-ratio", type=float, default=1.0, help="QC：图像 finite 数值比例的最小允许值。")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.samples_per_case < 1:
        raise ValueError("--samples-per-case must be >= 1")
    if args.min_component_volume_mm3 < 0:
        raise ValueError("--min-component-volume-mm3 must be >= 0")
    if args.patch_margin < 0:
        raise ValueError("--patch-margin must be >= 0")
    if args.pseudo_healthy_sigma <= 0:
        raise ValueError("--pseudo-healthy-sigma must be > 0")
    if args.alpha_sigma <= 0:
        raise ValueError("--alpha-sigma must be > 0")
    if args.preserve_contrast <= 0:
        raise ValueError("--preserve-contrast must be > 0")
    if not 0.0 <= args.shape_jitter_prob <= 1.0:
        raise ValueError("--shape-jitter-prob must be between 0 and 1")
    if args.max_center_sampling_tries < 1:
        raise ValueError("--max-center-sampling-tries must be >= 1")
    if args.fallback_center_candidates < 1:
        raise ValueError("--fallback-center-candidates must be >= 1")
    if args.min_pasted_volume_ratio <= 0 or args.min_pasted_volume_ratio > args.max_pasted_volume_ratio:
        raise ValueError("pasted volume ratio 的 QC 阈值不合法")
    if not 0.0 <= args.max_original_lesion_overlap <= 1.0:
        raise ValueError("--max-original-lesion-overlap must be between 0 and 1")
    if not 0.0 <= args.fallback_max_original_lesion_overlap <= 1.0:
        raise ValueError("--fallback-max-original-lesion-overlap must be between 0 and 1")
    parse_splits(args.splits)


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    validate_args(args)
    run(args)


if __name__ == "__main__":
    main()
