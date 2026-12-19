#!/usr/bin/env python
"""Step 14A: compare real MRI, VAE reconstructions, and generated samples.

This script is intentionally dependency-light so it can run in the local Codex
desktop runtime. It diagnoses whether current quality limits are already visible
in the frozen Step 8 autoencoder, or mainly appear after latent diffusion.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import struct
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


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


def open_binary(path: Path) -> bytes:
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as f:
            return f.read()
    return path.read_bytes()


def read_nifti(path: Path) -> np.ndarray:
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
    if int(dim[0]) < 3:
        raise ValueError(f"Expected a 3D NIfTI volume, got dim={dim} in {path}")
    shape = tuple(int(x) for x in dim[1:4])
    datatype = struct.unpack(endian + "h", raw[70:72])[0]
    bitpix = struct.unpack(endian + "h", raw[72:74])[0]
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

    arr = np.frombuffer(payload, dtype=dtype).reshape(shape, order="F")
    arr = np.asarray(arr, dtype=np.float32)
    if scl_slope not in (0.0, 1.0) and np.isfinite(scl_slope):
        arr = arr * scl_slope + scl_inter
    elif scl_inter != 0.0:
        arr = arr + scl_inter
    return arr


def finite_values(arr: np.ndarray) -> np.ndarray:
    values = np.asarray(arr, dtype=np.float32).ravel()
    return values[np.isfinite(values)]


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    x = finite_values(a)
    y = finite_values(b)
    if x.size != y.size:
        x = np.asarray(a, dtype=np.float32).ravel()
        y = np.asarray(b, dtype=np.float32).ravel()
        mask = np.isfinite(x) & np.isfinite(y)
        x = x[mask]
        y = y[mask]
    if x.size < 2 or float(np.std(x)) < 1e-8 or float(np.std(y)) < 1e-8:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def global_ssim_3d(a: np.ndarray, b: np.ndarray, data_range: float = 2.0) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 2:
        return math.nan
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mux = float(np.mean(x))
    muy = float(np.mean(y))
    vx = float(np.var(x))
    vy = float(np.var(y))
    cov = float(np.mean((x - mux) * (y - muy)))
    denom = (mux * mux + muy * muy + c1) * (vx + vy + c2)
    if denom == 0:
        return math.nan
    return ((2 * mux * muy + c1) * (2 * cov + c2)) / denom


def gradient_energy(arr: np.ndarray) -> float:
    arr = np.asarray(arr, dtype=np.float32)
    grads = np.gradient(arr)
    return float(np.mean([np.mean(np.abs(g)) for g in grads]))


def foreground_fraction(arr: np.ndarray, threshold: float) -> float:
    finite = np.isfinite(arr)
    if not finite.any():
        return 0.0
    return float(np.mean(arr[finite] > threshold))


def basic_metrics(arr: np.ndarray, prefix: str, foreground_threshold: float) -> dict[str, Any]:
    values = finite_values(arr)
    if values.size == 0:
        return {
            f"{prefix}_finite": False,
            f"{prefix}_empty": True,
        }
    return {
        f"{prefix}_finite": True,
        f"{prefix}_empty": bool(np.allclose(values, 0.0)),
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": float(np.std(values)),
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_max": float(np.max(values)),
        f"{prefix}_p01": float(np.percentile(values, 1)),
        f"{prefix}_p99": float(np.percentile(values, 99)),
        f"{prefix}_dynamic_range_p01_p99": float(np.percentile(values, 99) - np.percentile(values, 1)),
        f"{prefix}_foreground_fraction": foreground_fraction(arr, foreground_threshold),
        f"{prefix}_gradient_energy": gradient_energy(arr),
    }


def find_reconstruction_pairs(reconstruction_dir: Path) -> list[tuple[Path, Path, str]]:
    pairs = []
    for input_path in sorted(reconstruction_dir.glob("*_input.nii.gz")):
        recon_path = Path(str(input_path).replace("_input.nii.gz", "_recon.nii.gz"))
        if not recon_path.exists():
            continue
        stem = input_path.name.replace("_input.nii.gz", "")
        subject_id = stem.split("_")[-1]
        pairs.append((input_path, recon_path, subject_id))
    return pairs


def summarize_numeric(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"count": len(rows)}
    if not rows:
        return summary
    keys = sorted({key for row in rows for key in row})
    for key in keys:
        values = []
        for row in rows:
            value = row.get(key)
            if isinstance(value, bool) or value in ("", None):
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                values.append(number)
        if values:
            arr = np.asarray(values, dtype=np.float64)
            summary[f"{key}_mean"] = float(np.mean(arr))
            summary[f"{key}_std"] = float(np.std(arr))
            summary[f"{key}_min"] = float(np.min(arr))
            summary[f"{key}_max"] = float(np.max(arr))
    return summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def json_sanitize(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value).replace("\\", "/")
    if isinstance(value, dict):
        return {str(k): json_sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_sanitize(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def normalize_slice(slice_arr: np.ndarray) -> Image.Image:
    arr = np.asarray(slice_arr, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        scaled = np.zeros(arr.shape, dtype=np.uint8)
    else:
        lo = float(np.percentile(finite, 1))
        hi = float(np.percentile(finite, 99))
        if not math.isfinite(hi - lo) or hi <= lo:
            lo = float(np.min(finite))
            hi = float(np.max(finite))
        if hi <= lo:
            scaled = np.zeros(arr.shape, dtype=np.uint8)
        else:
            scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
            scaled = (scaled * 255).astype(np.uint8)
    return Image.fromarray(np.flipud(np.rot90(scaled)), mode="L").convert("RGB")


def colorize_diff(slice_arr: np.ndarray) -> Image.Image:
    arr = np.asarray(slice_arr, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0 or float(np.max(finite)) <= 0:
        norm = np.zeros(arr.shape, dtype=np.float32)
    else:
        hi = float(np.percentile(finite, 99))
        if hi <= 0:
            hi = float(np.max(finite))
        norm = np.clip(arr / max(hi, 1e-8), 0.0, 1.0)
    r = (norm * 255).astype(np.uint8)
    g = (np.sqrt(norm) * 160).astype(np.uint8)
    b = ((1.0 - norm) * 40).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=-1)
    return Image.fromarray(np.flipud(np.rot90(rgb)), mode="RGB")


def label_panel(image: Image.Image, label: str, size: int) -> Image.Image:
    panel = image.resize((size, size), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size + 22), "white")
    canvas.paste(panel, (0, 22))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 11)
    except OSError:
        font = ImageFont.load_default()
    draw.text((4, 5), label[:36], fill=(0, 0, 0), font=font)
    return canvas


def make_montage(
    recon_pairs: list[tuple[Path, Path, str]],
    generated_paths: list[Path],
    figure_path: Path,
    max_rows: int,
    panel_size: int,
) -> None:
    rows = []
    for row_index, (input_path, recon_path, subject_id) in enumerate(recon_pairs[:max_rows]):
        real = read_nifti(input_path)
        recon = read_nifti(recon_path)
        z = real.shape[2] // 2
        generated = read_nifti(generated_paths[row_index % len(generated_paths)]) if generated_paths else None
        panels = [
            label_panel(normalize_slice(real[:, :, z]), f"real {subject_id}", panel_size),
            label_panel(normalize_slice(recon[:, :, z]), f"recon {subject_id}", panel_size),
            label_panel(colorize_diff(np.abs(real[:, :, z] - recon[:, :, z])), "abs diff", panel_size),
        ]
        if generated is not None:
            gz = generated.shape[2] // 2
            panels.append(label_panel(normalize_slice(generated[:, :, gz]), generated_paths[row_index % len(generated_paths)].stem[:24], panel_size))
        width = sum(panel.width for panel in panels)
        row = Image.new("RGB", (width, panels[0].height), "white")
        x = 0
        for panel in panels:
            row.paste(panel, (x, 0))
            x += panel.width
        rows.append(row)
    if not rows:
        return
    montage = Image.new("RGB", (max(row.width for row in rows), sum(row.height for row in rows)), "white")
    y = 0
    for row in rows:
        montage.paste(row, (0, y))
        y += row.height
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    montage.save(figure_path)


def load_step8_summary(vae_run_dir: Path) -> dict[str, Any]:
    summary_path = vae_run_dir / "evaluation" / "vae_evaluation_summary.json"
    if not summary_path.exists():
        return {}
    return json.loads(summary_path.read_text(encoding="utf-8"))


def build_decision(summary: dict[str, Any]) -> dict[str, Any]:
    recon = summary.get("reconstruction_summary", {})
    generated = summary.get("generated_summary", {})
    step8 = summary.get("step8_existing_summary", {}).get("metric_summary", {})
    decision_flags: dict[str, Any] = {}
    lesion_mae = step8.get("lesion_mae_mean")
    nonlesion_mae = step8.get("nonlesion_mae_mean")
    if isinstance(lesion_mae, (int, float)) and isinstance(nonlesion_mae, (int, float)) and nonlesion_mae > 0:
        decision_flags["lesion_mae_to_nonlesion_mae_ratio"] = lesion_mae / nonlesion_mae
        decision_flags["lesion_detail_is_weaker_than_global_reconstruction"] = lesion_mae / nonlesion_mae > 2.0
    real_grad = recon.get("real_gradient_energy_mean")
    recon_grad = recon.get("recon_gradient_energy_mean")
    gen_grad = generated.get("generated_gradient_energy_mean")
    if isinstance(real_grad, (int, float)) and real_grad > 0:
        if isinstance(recon_grad, (int, float)):
            decision_flags["recon_gradient_energy_ratio"] = recon_grad / real_grad
        if isinstance(gen_grad, (int, float)):
            decision_flags["generated_gradient_energy_ratio_to_real"] = gen_grad / real_grad
    decision_flags["recommended_next_step"] = (
        "Step 14B high-quality autoencoder/decoder"
        if decision_flags.get("lesion_detail_is_weaker_than_global_reconstruction", False)
        else "Inspect montage, then decide between Step 14B and Step 16"
    )
    return decision_flags


def write_report(path: Path, summary: dict[str, Any]) -> None:
    decision = summary.get("decision", {})
    lines = [
        "# Step 14A Quality Diagnosis Report",
        "",
        f"- created_at: {summary.get('created_at')}",
        f"- reconstruction_pairs: {summary.get('reconstruction_summary', {}).get('count')}",
        f"- generated_samples_measured: {summary.get('generated_summary', {}).get('count')}",
        "",
        "## Reconstruction",
        "",
    ]
    for key in [
        "recon_mae_mean",
        "recon_rmse_mean",
        "recon_pearson_corr_mean",
        "recon_ssim3d_global_mean",
        "real_gradient_energy_mean",
        "recon_gradient_energy_mean",
    ]:
        value = summary.get("reconstruction_summary", {}).get(key)
        if isinstance(value, (int, float)):
            lines.append(f"- {key}: {value:.6f}")
    lines.extend(["", "## Generated Samples", ""])
    for key in [
        "generated_std_mean",
        "generated_dynamic_range_p01_p99_mean",
        "generated_foreground_fraction_mean",
        "generated_gradient_energy_mean",
    ]:
        value = summary.get("generated_summary", {}).get(key)
        if isinstance(value, (int, float)):
            lines.append(f"- {key}: {value:.6f}")
    lines.extend(["", "## Decision Flags", ""])
    for key, value in decision.items():
        if isinstance(value, float):
            lines.append(f"- {key}: {value:.6f}")
        else:
            lines.append(f"- {key}: {value}")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Use this as a bottleneck diagnosis, not as final image-quality validation.",
            "If real-to-reconstruction already loses lesion/detail fidelity, Step 14B should be prioritized before larger diffusion training.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    run_name = args.run_name or f"quality_diag_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = args.output_root / run_name
    figure_dir = args.figure_root / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    recon_pairs = find_reconstruction_pairs(args.vae_run_dir / "reconstructions")
    if not recon_pairs:
        raise RuntimeError(f"No reconstruction pairs found under {args.vae_run_dir / 'reconstructions'}")
    generated_paths = sorted(args.generated_dir.glob("*.nii.gz"))[: args.max_generated]

    reconstruction_rows = []
    for input_path, recon_path, subject_id in recon_pairs:
        real = read_nifti(input_path)
        recon = read_nifti(recon_path)
        diff = real - recon
        mse = float(np.mean(diff * diff))
        row = {
            "subject_id": subject_id,
            "real_path": str(input_path).replace("\\", "/"),
            "recon_path": str(recon_path).replace("\\", "/"),
            "recon_mae": float(np.mean(np.abs(diff))),
            "recon_mse": mse,
            "recon_rmse": math.sqrt(mse),
            "recon_pearson_corr": pearson_corr(real, recon),
            "recon_ssim3d_global": global_ssim_3d(real, recon),
            "recon_gradient_mae": float(np.mean([np.mean(np.abs(a - b)) for a, b in zip(np.gradient(real), np.gradient(recon))])),
            **basic_metrics(real, "real", args.foreground_threshold),
            **basic_metrics(recon, "recon", args.foreground_threshold),
        }
        reconstruction_rows.append(row)

    generated_rows = []
    for path in generated_paths:
        arr = read_nifti(path)
        generated_rows.append(
            {
                "sample_name": path.name,
                "sample_path": str(path).replace("\\", "/"),
                **basic_metrics(arr, "generated", args.foreground_threshold),
            }
        )

    write_csv(output_dir / "reconstruction_quality_metrics.csv", reconstruction_rows)
    write_csv(output_dir / "generated_quality_metrics.csv", generated_rows)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "run_name": run_name,
        "vae_run_dir": str(args.vae_run_dir).replace("\\", "/"),
        "generated_dir": str(args.generated_dir).replace("\\", "/"),
        "reconstruction_summary": summarize_numeric(reconstruction_rows),
        "generated_summary": summarize_numeric(generated_rows),
        "step8_existing_summary": load_step8_summary(args.vae_run_dir),
    }
    summary["decision"] = build_decision(summary)
    (output_dir / "quality_summary.json").write_text(
        json.dumps(json_sanitize(summary), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_report(output_dir / "quality_report.md", summary)
    make_montage(
        recon_pairs,
        generated_paths,
        figure_dir / "real_vs_recon_vs_sample.png",
        max_rows=args.max_montage_rows,
        panel_size=args.panel_size,
    )
    print(f"[done] wrote Step 14A diagnosis to {output_dir}")
    print(f"[done] wrote montage to {figure_dir / 'real_vs_recon_vs_sample.png'}")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Step 14A quality diagnosis for real/recon/generated MRI.")
    parser.add_argument("--vae-run-dir", type=Path, default=Path("code/step_8_3d_vae/step8-success-best-output"))
    parser.add_argument(
        "--generated-dir",
        type=Path,
        default=Path("code/ultra/13b_controllability_stress/samples/ultra_step13b_20260624_221010/generated_mri"),
    )
    parser.add_argument("--output-root", type=Path, default=Path("code/ultra/14a_quality_diagnosis/outputs"))
    parser.add_argument("--figure-root", type=Path, default=Path("code/ultra/14a_quality_diagnosis/figures"))
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--max-generated", type=int, default=200)
    parser.add_argument("--max-montage-rows", type=int, default=4)
    parser.add_argument("--panel-size", type=int, default=160)
    parser.add_argument("--foreground-threshold", type=float, default=-0.95)
    return parser


def main() -> None:
    args = make_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
