#!/usr/bin/env python
"""第二阶段：医学图像预处理。

本脚本默认只读取 `data/`，不会修改原始数据。
预处理后的新数据默认写入 `data-new/`。
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

np = None
ndimage = None
nib = None


# =============================================================================
# 路径配置区：你以后主要修改这里
# =============================================================================

# TODO：原始整理后的数据根目录。脚本只读取这里，不会改动这里的文件。
# 默认结构：
#   data/BONBID_HIE
#   data/dHCP
#   data/FeTA
DEFAULT_INPUT_ROOT = Path("data")

# TODO：预处理后的新数据输出目录。为了保护原始 data，默认写到 data-new。
DEFAULT_OUTPUT_ROOT = Path("data-new")

# TODO：如果 metadata.csv 里保存的是旧机器上的绝对路径，在这里添加替换规则。
# 例子：
# PATH_REPLACEMENTS = {
#     "E:/organized_data": "data",
#     "E:\\organized_data": "data",
#     "<OLD_DATA_ROOT>": "<NEW_DATA_ROOT>",
# }
PATH_REPLACEMENTS = {
    "<PROJECT_ROOT>/data": "code/data",
}

# TODO：默认预处理参数。命令行参数会覆盖这里。
DEFAULT_TARGET_SPACING = ("1.0", "1.0", "1.0")
DEFAULT_TARGET_SHAPE = ("128", "128", "128")
DEFAULT_NORMALIZATION = "zscore"
DEFAULT_CLIP = ("0.5", "99.5")


# =============================================================================
# 数据集结构配置区：一般不需要修改
# =============================================================================

MASK_DIRS = {
    "BONBID_HIE": "lesion_masks",
    "dHCP": "tissue_masks",
    "FeTA": "tissue_masks",
}


def ensure_runtime_dependencies() -> None:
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
        raise RuntimeError(f"Missing dependencies: {packages}. Install with: pip install {packages}")
    np = _np
    ndimage = _ndimage
    nib = _nib


@dataclass
class Case:
    dataset: str
    subject_id: str
    split: str
    group: str
    image_path: Path
    mask_path: Path | None
    image_type: str
    mask_type: str


def parse_triplet(values: list[str], cast):
    if len(values) != 3:
        raise argparse.ArgumentTypeError("Expected exactly 3 values.")
    return tuple(cast(v) for v in values)


def load_cases(in_root: Path, dataset: str, layout: str) -> list[Case]:
    if layout == "auto":
        layout = "dhcp_split" if is_dhcp_split_layout(in_root) else "standard"
    if layout == "dhcp_split":
        return load_dhcp_split_cases(in_root)

    names = list(MASK_DIRS) if dataset == "all" else [dataset]
    cases: list[Case] = []
    for name in names:
        meta = in_root / name / "metadata.csv"
        if meta.exists():
            with meta.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    image_path = Path(row["image_path"])
                    mask_text = row.get("mask_path", "")
                    cases.append(
                        Case(
                            dataset=name,
                            subject_id=row.get("subject_id", image_path.stem),
                            split=row.get("split", "all"),
                            group=row.get("group", ""),
                            image_path=image_path if image_path.is_absolute() else Path(row["image_path"]),
                            mask_path=None if not mask_text else Path(mask_text),
                            image_type=row.get("image_type", "MRI"),
                            mask_type=row.get("mask_type", "mask"),
                        )
                    )
        else:
            image_dir = in_root / name / "images"
            mask_dir = in_root / name / MASK_DIRS[name]
            for image_path in sorted(image_dir.glob("*.nii.gz")):
                sid = image_path.name.replace(".nii.gz", "")
                mask_path = find_matching_mask(mask_dir, sid)
                cases.append(Case(name, sid, "all", "", image_path, mask_path, "MRI", "mask"))
    return cases


def normalize_path_text(path_text: str) -> str:
    return path_text.strip().replace("\\", "/")


def apply_path_replacements(path: Path) -> Path:
    text = normalize_path_text(str(path))
    for old_prefix, new_prefix in PATH_REPLACEMENTS.items():
        old = normalize_path_text(old_prefix).rstrip("/")
        new = normalize_path_text(new_prefix).rstrip("/")
        if text == old:
            return Path(new)
        if text.startswith(old + "/"):
            return Path(new + text[len(old):])
    return path


def is_dhcp_split_layout(in_root: Path) -> bool:
    return any(
        (in_root / group / "dHCP" / "metadata.csv").exists() or (in_root / group / "metadata.csv").exists()
        for group in ("normal", "abnormal")
    )


def load_dhcp_split_cases(in_root: Path) -> list[Case]:
    cases: list[Case] = []
    for group in ("normal", "abnormal"):
        meta = in_root / group / "dHCP" / "metadata.csv"
        if not meta.exists():
            meta = in_root / group / "metadata.csv"
        if not meta.exists():
            continue
        with meta.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                image_text = row.get("image_path", "")
                if not image_text:
                    continue
                image_path = Path(image_text)
                mask_text = row.get("mask_path", "")
                cases.append(
                    Case(
                        dataset="dHCP",
                        subject_id=row.get("subject_id", image_path.stem),
                        split=row.get("split", "all"),
                        group=group,
                        image_path=image_path,
                        mask_path=None if not mask_text else Path(mask_text),
                        image_type=row.get("image_type", "T2w"),
                        mask_type=row.get("mask_type", "tissue"),
                    )
                )
    return cases


def resolve_path(path: Path, in_root: Path, dataset: str, role: str) -> Path:
    path = apply_path_replacements(path)
    if path.exists():
        return path

    candidates = []
    if not path.is_absolute():
        candidates.extend([path, in_root / path, in_root.parent / path])

    dataset_root = in_root / dataset
    role_dir = "images" if role == "image" else MASK_DIRS[dataset]
    candidates.append(dataset_root / role_dir / path.name)

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return path


def find_matching_mask(mask_dir: Path, subject_id: str) -> Path | None:
    if not mask_dir.exists():
        return None
    simplified = subject_id.lower().replace("_adc", "").replace("_t2w", "")
    for path in sorted(mask_dir.glob("*.nii.gz")):
        name = path.name.lower()
        if simplified in name or subject_id.lower() in name:
            return path
    return None


def load_ras(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float], tuple[int, int, int]]:
    img = nib.load(str(path))
    original_shape = tuple(int(x) for x in img.shape[:3])
    canonical = nib.as_closest_canonical(img)
    data = np.asarray(canonical.get_fdata(dtype=np.float32))
    spacing = tuple(float(x) for x in canonical.header.get_zooms()[:3])
    affine = canonical.affine.copy()
    return data, affine, spacing, original_shape


def resample_volume(
    data: np.ndarray,
    current_spacing: tuple[float, float, float],
    target_spacing: tuple[float, float, float],
    order: int,
) -> np.ndarray:
    zoom = tuple(current_spacing[i] / target_spacing[i] for i in range(3))
    if all(abs(z - 1.0) < 1e-3 for z in zoom):
        return data
    return ndimage.zoom(data, zoom=zoom, order=order)


def center_crop_or_pad(data: np.ndarray, target_shape: tuple[int, int, int], pad_value: float) -> np.ndarray:
    result = data
    for axis, target in enumerate(target_shape):
        size = result.shape[axis]
        if size > target:
            start = (size - target) // 2
            end = start + target
            slices = [slice(None)] * 3
            slices[axis] = slice(start, end)
            result = result[tuple(slices)]
        elif size < target:
            before = (target - size) // 2
            after = target - size - before
            pad_width = [(0, 0), (0, 0), (0, 0)]
            pad_width[axis] = (before, after)
            result = np.pad(result, pad_width, mode="constant", constant_values=pad_value)
    return result


def robust_brain_mask(data: np.ndarray) -> np.ndarray:
    finite = np.isfinite(data)
    if not finite.any():
        return np.zeros(data.shape, dtype=bool)
    values = data[finite]
    threshold = np.percentile(values, 10)
    mask = finite & (data > threshold)
    mask = ndimage.binary_fill_holes(mask)
    mask = ndimage.binary_opening(mask, iterations=1)
    mask = ndimage.binary_closing(mask, iterations=2)
    labels, count = ndimage.label(mask)
    if count <= 1:
        return mask
    sizes = ndimage.sum(mask, labels, index=np.arange(1, count + 1))
    largest = int(np.argmax(sizes) + 1)
    return labels == largest


def apply_n4_bias_correction(data: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    try:
        import SimpleITK as sitk
    except ImportError as exc:
        raise RuntimeError("N4 bias correction requires SimpleITK.") from exc

    image = sitk.GetImageFromArray(np.transpose(data.astype(np.float32), (2, 1, 0)))
    if mask is None:
        mask = robust_brain_mask(data)
    sitk_mask = sitk.GetImageFromArray(np.transpose(mask.astype(np.uint8), (2, 1, 0)))
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrected = corrector.Execute(image, sitk_mask)
    arr = sitk.GetArrayFromImage(corrected)
    return np.transpose(arr, (2, 1, 0)).astype(np.float32)


def normalize_intensity(data: np.ndarray, method: str, clip: tuple[float, float], mask: np.ndarray | None) -> np.ndarray:
    data = data.astype(np.float32)
    finite = np.isfinite(data)
    valid = finite if mask is None or not mask.any() else finite & mask
    if not valid.any():
        return np.zeros_like(data, dtype=np.float32)

    lo, hi = np.percentile(data[valid], clip)
    if math.isclose(float(lo), float(hi)):
        clipped = np.where(finite, data, 0).astype(np.float32)
    else:
        clipped = np.clip(data, lo, hi).astype(np.float32)

    values = clipped[valid]
    if method == "none":
        out = clipped
    elif method == "zscore":
        mean = float(values.mean())
        std = float(values.std())
        out = (clipped - mean) / max(std, 1e-6)
    elif method == "minmax":
        mn = float(values.min())
        mx = float(values.max())
        out = (clipped - mn) / max(mx - mn, 1e-6)
    else:
        raise ValueError(f"Unknown normalization method: {method}")

    out[~finite] = 0
    return out.astype(np.float32)


def save_nifti(data: np.ndarray, path: Path, spacing: tuple[float, float, float], dtype: np.dtype) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    img = nib.Nifti1Image(data.astype(dtype), affine)
    img.header.set_zooms(spacing)
    nib.save(img, str(path))


def qc_metrics(data: np.ndarray, spacing: tuple[float, float, float]) -> dict[str, str]:
    finite = np.isfinite(data)
    if not finite.any():
        return {
            "shape": "x".join(map(str, data.shape)),
            "spacing": "x".join(f"{x:.4g}" for x in spacing),
            "finite_ratio": "0",
            "nonzero_ratio": "0",
            "mean": "nan",
            "std": "nan",
            "p05": "nan",
            "p995": "nan",
        }
    values = data[finite]
    return {
        "shape": "x".join(map(str, data.shape)),
        "spacing": "x".join(f"{x:.4g}" for x in spacing),
        "finite_ratio": f"{finite.mean():.6f}",
        "nonzero_ratio": f"{(np.abs(data) > 1e-8).mean():.6f}",
        "mean": f"{values.mean():.6g}",
        "std": f"{values.std():.6g}",
        "p05": f"{np.percentile(values, 0.5):.6g}",
        "p995": f"{np.percentile(values, 99.5):.6g}",
    }


def read_exclude_list(path: Path | None) -> set[str]:
    if path is None or not path.exists():
        return set()
    excluded = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            item = line.strip()
            if item and not item.startswith("#"):
                excluded.add(item)
    return excluded


def process_case(
    case: Case,
    in_root: Path,
    out_root: Path,
    target_spacing: tuple[float, float, float],
    target_shape: tuple[int, int, int],
    norm: str,
    clip: tuple[float, float],
    skull_strip: str,
    n4: bool,
    overwrite: bool,
) -> tuple[dict[str, str], dict[str, str]]:
    image_path = resolve_path(case.image_path, in_root, case.dataset, "image")
    mask_path = None if case.mask_path is None else resolve_path(case.mask_path, in_root, case.dataset, "mask")

    mask_dir = MASK_DIRS[case.dataset]
    dataset_root = out_root / case.dataset if not case.group else out_root / case.group / case.dataset
    out_img = dataset_root / "images" / f"{case.subject_id}.nii.gz"
    out_mask = None if mask_path is None or not mask_path.exists() else dataset_root / mask_dir / f"{case.subject_id}_{case.mask_type}.nii.gz"

    if out_img.exists() and (out_mask is None or out_mask.exists()) and not overwrite:
        data, _, spacing, original_shape = load_ras(out_img)
        qc = qc_metrics(data, spacing)
        metadata = make_metadata_row(case, out_img, out_mask, original_shape, spacing, "skipped_existing")
        return metadata, qc

    data, _, spacing, original_shape = load_ras(image_path)
    data = resample_volume(data, spacing, target_spacing, order=3)

    mask_data = None
    if mask_path is not None and mask_path.exists():
        mask_data, _, mask_spacing, _ = load_ras(mask_path)
        mask_data = resample_volume(mask_data, mask_spacing, target_spacing, order=0)
        mask_data = np.rint(mask_data).astype(np.int16)

    brain_mask = None
    if skull_strip == "threshold":
        brain_mask = robust_brain_mask(data)
        data = data * brain_mask
    elif skull_strip == "mask" and mask_data is not None:
        brain_mask = mask_data > 0
        data = data * brain_mask

    if n4:
        data = apply_n4_bias_correction(data, brain_mask)

    data = normalize_intensity(data, norm, clip, brain_mask)
    data = center_crop_or_pad(data, target_shape, pad_value=0)

    if mask_data is not None:
        mask_data = center_crop_or_pad(mask_data, target_shape, pad_value=0)
        save_nifti(mask_data, out_mask, target_spacing, np.int16)

    save_nifti(data, out_img, target_spacing, np.float32)
    qc = qc_metrics(data, target_spacing)
    metadata = make_metadata_row(case, out_img, out_mask, original_shape, spacing, "processed")
    return metadata, qc


def assert_safe_roots(in_root: Path, out_root: Path) -> None:
    input_root = in_root.resolve()
    output_root = out_root.resolve()
    if input_root == output_root:
        raise RuntimeError(f"输出目录不能和输入目录相同：{output_root}")
    try:
        output_root.relative_to(input_root)
    except ValueError:
        return
    raise RuntimeError(f"输出目录不能放在输入 data 目录里面：{output_root}")


def resolve_input_root(in_root: Path) -> Path:
    """自动识别常见 data 目录位置。"""
    if in_root.exists():
        return in_root
    if in_root == DEFAULT_INPUT_ROOT:
        fallback = Path("code/data")
        if fallback.exists():
            print(f"[auto input] data 不存在，自动使用 {fallback}")
            return fallback
    return in_root


def make_metadata_row(
    case: Case,
    out_img: Path,
    out_mask: Path | None,
    original_shape: tuple[int, int, int],
    original_spacing: tuple[float, float, float],
    status: str,
) -> dict[str, str]:
    return {
        "dataset": case.dataset,
        "subject_id": case.subject_id,
        "group": case.group,
        "split": case.split,
        "image_path": str(out_img).replace("\\", "/"),
        "mask_path": "" if out_mask is None else str(out_mask).replace("\\", "/"),
        "image_type": case.image_type,
        "mask_type": case.mask_type,
        "original_shape": "x".join(map(str, original_shape)),
        "original_spacing": "x".join(f"{x:.4g}" for x in original_spacing),
        "status": status,
    }


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 image preprocessing.")
    parser.add_argument("--in-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--dataset", choices=["all", "BONBID_HIE", "dHCP", "FeTA"], default="all")
    parser.add_argument(
        "--group",
        choices=["all", "normal", "abnormal"],
        default="all",
        help="For split dHCP data, process all groups or only one group.",
    )
    parser.add_argument(
        "--layout",
        choices=["auto", "standard", "dhcp_split"],
        default="auto",
        help="standard: data/dHCP; dhcp_split: normal/dHCP and abnormal/dHCP; auto detects both.",
    )
    parser.add_argument("--target-spacing", nargs=3, default=DEFAULT_TARGET_SPACING)
    parser.add_argument("--target-shape", nargs=3, default=DEFAULT_TARGET_SHAPE)
    parser.add_argument("--norm", choices=["zscore", "minmax", "none"], default=DEFAULT_NORMALIZATION)
    parser.add_argument("--clip", nargs=2, default=DEFAULT_CLIP)
    parser.add_argument("--skull-strip", choices=["none", "threshold", "mask"], default="none")
    parser.add_argument("--n4", action="store_true")
    parser.add_argument("--exclude-list", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="List cases and settings without writing outputs.")
    parser.add_argument("--limit", type=int, default=0, help="Optional test limit; 0 means all cases.")
    args = parser.parse_args()
    args.in_root = resolve_input_root(args.in_root)
    assert_safe_roots(args.in_root, args.out_root)

    target_spacing = parse_triplet(list(args.target_spacing), float)
    target_shape = parse_triplet(list(args.target_shape), int)
    clip = tuple(float(x) for x in args.clip)
    if clip[0] < 0 or clip[1] > 100 or clip[0] >= clip[1]:
        raise ValueError("--clip must be percentile values such as 0.5 99.5")

    excluded = read_exclude_list(args.exclude_list)
    cases = load_cases(args.in_root, args.dataset, args.layout)
    if args.group != "all":
        cases = [case for case in cases if case.group == args.group]
    if args.limit > 0:
        cases = cases[: args.limit]

    if args.dry_run:
        print(f"[input] {args.in_root}")
        print(f"[output] {args.out_root}")
        print(f"[cases] {len(cases)}")
        print(f"[target_spacing] {target_spacing}")
        print(f"[target_shape] {target_shape}")
        print(f"[norm] {args.norm}, clip={clip}, skull_strip={args.skull_strip}, n4={args.n4}")
        for case in cases[:10]:
            label = f"{case.dataset}/{case.subject_id}" if not case.group else f"{case.group}/{case.dataset}/{case.subject_id}"
            print(f"[case] {label} image={case.image_path} mask={case.mask_path or ''}")
        if len(cases) > 10:
            print(f"[case] ... {len(cases) - 10} more")
        return

    ensure_runtime_dependencies()

    metadata_by_output: dict[tuple[str, str], list[dict[str, str]]] = {}
    qc_rows: list[dict[str, str]] = []

    for case in cases:
        exclude_keys = {case.subject_id, f"{case.dataset}/{case.subject_id}", f"{case.dataset},{case.subject_id}"}
        if excluded & exclude_keys:
            continue
        print(f"[process] {case.dataset} {case.subject_id}")
        metadata, qc = process_case(
            case,
            args.in_root,
            args.out_root,
            target_spacing,
            target_shape,
            args.norm,
            clip,
            args.skull_strip,
            args.n4,
            args.overwrite,
        )
        metadata_by_output.setdefault((case.group, case.dataset), []).append(metadata)
        qc.update({"dataset": case.dataset, "group": case.group, "subject_id": case.subject_id})
        qc_rows.append(qc)

    for (group, dataset_name), rows in metadata_by_output.items():
        dataset_root = args.out_root / dataset_name if not group else args.out_root / group / dataset_name
        write_csv(dataset_root / "metadata.csv", rows)
    write_csv(args.out_root / "qc_report.csv", qc_rows)
    print(f"[done] processed {len(qc_rows)} cases -> {args.out_root}")


if __name__ == "__main__":
    main()
