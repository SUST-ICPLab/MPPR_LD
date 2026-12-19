#!/usr/bin/env python
"""Create a compact montage for Step 13 counterfactual samples."""

from __future__ import annotations

import argparse
import gzip
import json
import struct
from pathlib import Path

import numpy as np


def read_nifti(path: Path) -> np.ndarray:
    raw = gzip.open(path, "rb").read() if str(path).endswith(".gz") else path.read_bytes()
    le = struct.unpack("<i", raw[:4])[0]
    be = struct.unpack(">i", raw[:4])[0]
    endian = "<" if le == 348 else ">" if be == 348 else None
    if endian is None:
        raise ValueError(f"Invalid NIfTI header: {path}")
    dim = struct.unpack(endian + "8h", raw[40:56])
    shape = tuple(int(x) for x in dim[1:4])
    datatype = struct.unpack(endian + "h", raw[70:72])[0]
    offset = int(struct.unpack(endian + "f", raw[108:112])[0] or 352)
    dtype_map = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64, 256: np.int8, 512: np.uint16, 768: np.uint32}
    dtype = np.dtype(dtype_map[datatype]).newbyteorder(endian)
    arr = np.frombuffer(raw, dtype=dtype, count=int(np.prod(shape)), offset=offset).astype(np.float32)
    return arr.reshape(shape, order="F")


def resolve_path(path_text: str, cwd: Path) -> Path | None:
    if not path_text:
        return None
    path = Path(path_text)
    for candidate in [path, cwd / path]:
        if candidate.exists():
            return candidate
    return None


def center_crop_or_pad(volume: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
    result = np.zeros(target_shape, dtype=np.float32)
    src_slices = []
    dst_slices = []
    for src_size, dst_size in zip(volume.shape, target_shape):
        if src_size >= dst_size:
            start = (src_size - dst_size) // 2
            src_slices.append(slice(start, start + dst_size))
            dst_slices.append(slice(0, dst_size))
        else:
            start = (dst_size - src_size) // 2
            src_slices.append(slice(0, src_size))
            dst_slices.append(slice(start, start + src_size))
    result[tuple(dst_slices)] = volume[tuple(src_slices)]
    return result


def lesion_mask(row: dict, target_shape: tuple[int, int, int]) -> np.ndarray:
    if row.get("lesion_index") is None:
        return np.zeros(target_shape, dtype=bool)
    meta = row.get("lesion_metadata") or {}
    path = resolve_path(str(meta.get("mask_path", "")), Path.cwd())
    if path is None:
        return np.zeros(target_shape, dtype=bool)
    return center_crop_or_pad((read_nifti(path) > 0).astype(np.float32), target_shape) > 0


def choose_slice(mask: np.ndarray, fallback_shape: tuple[int, int, int]) -> int:
    if mask.any():
        counts = mask.sum(axis=(0, 1))
        return int(np.argmax(counts))
    return fallback_shape[2] // 2


def normalize_slice(arr: np.ndarray) -> np.ndarray:
    finite = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = np.percentile(finite, [1, 99])
    if hi <= lo:
        return np.zeros_like(finite)
    return np.clip((finite - lo) / (hi - lo), 0.0, 1.0)


def visualize(args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt

    config = json.loads((args.sample_dir / "sampling_config.json").read_text(encoding="utf-8-sig"))
    metadata = config.get("condition_metadata") or []
    image_paths = sorted((args.sample_dir / "generated_mri").glob("*.nii.gz"))
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(metadata):
        groups.setdefault(str(row.get("pair_id")), []).append(index)
    selected_groups = list(groups.items())[: args.max_groups]
    if not selected_groups:
        raise RuntimeError("No counterfactual groups found.")

    max_variants = max(len(indices) for _, indices in selected_groups)
    columns = max_variants + max_variants - 1
    fig, axes = plt.subplots(len(selected_groups), columns, figsize=(3.0 * columns, 3.0 * len(selected_groups)), squeeze=False)
    for row_index, (pair_id, indices) in enumerate(selected_groups):
        images = [read_nifti(image_paths[index]) for index in indices]
        masks = [lesion_mask(metadata[index], images[0].shape) for index in indices]
        union_mask = np.logical_or.reduce(masks) if masks else np.zeros(images[0].shape, dtype=bool)
        z = choose_slice(union_mask, images[0].shape)
        base = images[0]
        for col in range(columns):
            axes[row_index, col].axis("off")
        for variant_col, index in enumerate(indices):
            ax = axes[row_index, variant_col]
            arr2d = normalize_slice(images[variant_col][:, :, z]).T
            ax.imshow(arr2d, cmap="gray", origin="lower")
            mask2d = masks[variant_col][:, :, z].T
            if mask2d.any():
                ax.contour(mask2d, levels=[0.5], colors="red", linewidths=0.8)
            title = str(metadata[index].get("variant_name", f"sample_{index}"))
            ax.set_title(f"{pair_id}\n{title}", fontsize=8)
        for diff_col, variant_col in enumerate(range(1, len(indices)), start=max_variants):
            ax = axes[row_index, diff_col]
            diff = np.abs(images[variant_col] - base)
            vmax = max(float(np.percentile(diff, 99)), 1e-6)
            ax.imshow(diff[:, :, z].T, cmap="magma", origin="lower", vmin=0, vmax=vmax)
            ax.set_title(f"abs diff\n{metadata[indices[variant_col]].get('variant_name')}", fontsize=8)
    output_dir = args.output_dir or Path("code/step_13_counterfactual_sampling/figures") / args.sample_dir.name
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_dir / "counterfactual_montage.png", dpi=180)
    plt.close(fig)
    print(f"[done] Step 13 montage: {output_dir / 'counterfactual_montage.png'}", flush=True)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize Step 13 counterfactual samples.")
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-groups", type=int, default=4)
    return parser


def main() -> None:
    args = make_parser().parse_args()
    visualize(args)


if __name__ == "__main__":
    main()
