#!/usr/bin/env python
"""Step 8: train a compact 3D VAE for neonatal/fetal MRI volumes.

This script is the bridge from the current preprocessing and baseline work to
latent diffusion. It reads the project metadata CSV files, loads NIfTI volumes,
trains a 3D convolutional VAE, and writes checkpoints plus reconstruction QC.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import random
import struct
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
except ImportError as exc:  # pragma: no cover - exercised on machines without torch.
    raise RuntimeError(
        "PyTorch is required for Step 8. Install torch on the training server, "
        "then rerun this script."
    ) from exc


DEFAULT_DATA_ROOT = Path("data-new")
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
DATASET_DIRS = ("BONBID_HIE", "FeTA", "dHCP", "normal/dHCP", "abnormal/dHCP")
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
class MRICase:
    dataset: str
    subject_id: str
    split: str
    image_path: Path
    mask_path: Path | None
    image_type: str


def open_binary(path: Path) -> bytes:
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as f:
            return f.read()
    return path.read_bytes()


def read_nifti(path: Path) -> NiftiVolume:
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


def write_nifti_float32(path: Path, data: np.ndarray, spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> None:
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


def resolve_path(path_text: str, data_root: Path, dataset_root: Path) -> Path:
    path = Path(path_text.strip().strip('"').replace("\\", "/"))
    candidates = [path]
    if not path.is_absolute():
        candidates.extend([Path.cwd() / path, data_root / path, dataset_root / path, data_root.parent / path])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return path


def load_metadata_cases(data_root: Path, dataset_filter: set[str], split_filter: set[str] | None) -> list[MRICase]:
    cases: list[MRICase] = []
    for dataset_dir in DATASET_DIRS:
        dataset_root = data_root / dataset_dir
        metadata_path = dataset_root / "metadata.csv"
        if not metadata_path.exists():
            continue
        with metadata_path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                dataset = row.get("dataset", dataset_dir).strip() or dataset_dir
                if dataset_filter and dataset not in dataset_filter and dataset_dir not in dataset_filter:
                    continue
                split = row.get("split", "").strip().lower() or "all"
                if split_filter is not None and split not in split_filter and split != "all":
                    continue
                image_text = row.get("image_path", "").strip()
                subject_id = row.get("subject_id", "").strip()
                if not image_text or not subject_id:
                    continue
                image_path = resolve_path(image_text, data_root, dataset_root)
                mask_text = row.get("mask_path", "").strip()
                mask_path = resolve_path(mask_text, data_root, dataset_root) if mask_text else None
                if image_path.exists():
                    cases.append(
                        MRICase(
                            dataset=dataset,
                            subject_id=subject_id,
                            split=split,
                            image_path=image_path,
                            mask_path=mask_path if mask_path and mask_path.exists() else None,
                            image_type=row.get("image_type", "").strip(),
                        )
                    )
    return cases


def parse_csv_set(text: str) -> set[str] | None:
    normalized = text.strip().lower()
    if normalized in {"all", "*"}:
        return None
    values = {part.strip() for part in text.split(",") if part.strip()}
    return values or None


def robust_normalize(volume: np.ndarray, percentile_low: float, percentile_high: float) -> np.ndarray:
    arr = np.asarray(volume, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros(arr.shape, dtype=np.float32)
    lo = float(np.percentile(finite, percentile_low))
    hi = float(np.percentile(finite, percentile_high))
    if not math.isfinite(hi - lo) or hi <= lo:
        mean = float(np.mean(finite))
        std = float(np.std(finite)) or 1.0
        arr = (arr - mean) / std
        return np.clip(arr, -5.0, 5.0) / 5.0
    arr = np.clip(arr, lo, hi)
    arr = (arr - lo) / (hi - lo)
    return (arr * 2.0 - 1.0).astype(np.float32)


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


class MRIVolumeDataset(Dataset):
    def __init__(self, cases: list[MRICase], target_shape: tuple[int, int, int], percentile_low: float, percentile_high: float):
        self.cases = cases
        self.target_shape = target_shape
        self.percentile_low = percentile_low
        self.percentile_high = percentile_high

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, index: int) -> dict[str, Any]:
        case = self.cases[index]
        volume = read_nifti(case.image_path).data
        volume = robust_normalize(volume, self.percentile_low, self.percentile_high)
        volume = center_crop_or_pad(volume, self.target_shape)
        if case.mask_path is not None:
            lesion = center_crop_or_pad((read_nifti(case.mask_path).data > 0).astype(np.float32), self.target_shape)
        else:
            lesion = np.zeros(self.target_shape, dtype=np.float32)
        foreground = (volume > -0.95).astype(np.float32)
        return {
            "image": torch.from_numpy(volume[None, ...]),
            "lesion": torch.from_numpy(lesion[None, ...]),
            "foreground": torch.from_numpy(foreground[None, ...]),
            "subject_id": case.subject_id,
            "dataset": case.dataset,
        }


class ConvBlock3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
            nn.GroupNorm(num_groups=min(8, out_channels), num_channels=out_channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=min(8, out_channels), num_channels=out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class VAE3D(nn.Module):
    def __init__(self, input_shape: tuple[int, int, int], base_channels: int, latent_channels: int):
        super().__init__()
        self.input_shape = input_shape
        self.encoder = nn.Sequential(
            ConvBlock3d(1, base_channels, stride=1),
            ConvBlock3d(base_channels, base_channels * 2, stride=2),
            ConvBlock3d(base_channels * 2, base_channels * 4, stride=2),
            ConvBlock3d(base_channels * 4, base_channels * 8, stride=2),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, *input_shape)
            encoded = self.encoder(dummy)
        self.encoded_shape = tuple(encoded.shape[1:])
        self.conv_mu = nn.Conv3d(base_channels * 8, latent_channels, kernel_size=1)
        self.conv_logvar = nn.Conv3d(base_channels * 8, latent_channels, kernel_size=1)
        self.conv_decode = nn.Conv3d(latent_channels, base_channels * 8, kernel_size=1)
        self.decoder = nn.Sequential(
            ConvBlock3d(base_channels * 8, base_channels * 8),
            nn.ConvTranspose3d(base_channels * 8, base_channels * 4, kernel_size=4, stride=2, padding=1),
            nn.SiLU(inplace=True),
            ConvBlock3d(base_channels * 4, base_channels * 4),
            nn.ConvTranspose3d(base_channels * 4, base_channels * 2, kernel_size=4, stride=2, padding=1),
            nn.SiLU(inplace=True),
            ConvBlock3d(base_channels * 2, base_channels * 2),
            nn.ConvTranspose3d(base_channels * 2, base_channels, kernel_size=4, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv3d(base_channels, 1, kernel_size=3, padding=1),
            nn.Tanh(),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(x)
        return self.conv_mu(features), self.conv_logvar(features)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        features = self.conv_decode(z)
        recon = self.decoder(features)
        return recon[..., : self.input_shape[0], : self.input_shape[1], : self.input_shape[2]]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        recon = self.decode(self.reparameterize(mu, logvar))
        return recon, mu, logvar

    def reconstruct(self, x: torch.Tensor, latent_source: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        if latent_source == "mu":
            latent = mu
        else:
            latent = self.reparameterize(mu, logvar)
        return self.decode(latent), mu, logvar


def split_cases(cases: list[MRICase], val_fraction: float, seed: int) -> tuple[list[MRICase], list[MRICase]]:
    rng = random.Random(seed)
    shuffled = list(cases)
    rng.shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * val_fraction))) if len(shuffled) > 1 else 0
    return shuffled[val_count:], shuffled[:val_count]


def gradient_l1(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    losses = []
    for dim in (2, 3, 4):
        losses.append(F.l1_loss(recon.diff(dim=dim), target.diff(dim=dim)))
    return torch.stack(losses).mean()


def high_frequency_l1(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    recon_blur = F.avg_pool3d(recon, kernel_size=3, stride=1, padding=1)
    target_blur = F.avg_pool3d(target, kernel_size=3, stride=1, padding=1)
    return F.l1_loss(recon - recon_blur, target - target_blur)


def lesion_boundary_l1(recon: torch.Tensor, target: torch.Tensor, lesion: torch.Tensor) -> torch.Tensor:
    if float(torch.sum(lesion).detach()) <= 0:
        return recon.new_tensor(0.0)
    lesion = (lesion > 0.5).to(dtype=recon.dtype)
    dilated = F.max_pool3d(lesion, kernel_size=3, stride=1, padding=1)
    eroded = 1.0 - F.max_pool3d(1.0 - lesion, kernel_size=3, stride=1, padding=1)
    boundary = torch.clamp(dilated - eroded, min=0.0, max=1.0)
    return torch.sum(torch.abs(recon - target) * boundary) / torch.clamp(torch.sum(boundary), min=1.0)


def lesion_contrast_l1(recon: torch.Tensor, target: torch.Tensor, lesion: torch.Tensor) -> torch.Tensor:
    if float(torch.sum(lesion).detach()) <= 0:
        return recon.new_tensor(0.0)
    lesion = (lesion > 0.5).to(dtype=recon.dtype)
    shell = F.max_pool3d(lesion, kernel_size=7, stride=1, padding=3) - lesion
    shell = torch.clamp(shell, min=0.0, max=1.0)
    if float(torch.sum(shell).detach()) <= 0:
        shell = 1.0 - lesion
    lesion_count = torch.clamp(torch.sum(lesion, dim=(1, 2, 3, 4)), min=1.0)
    shell_count = torch.clamp(torch.sum(shell, dim=(1, 2, 3, 4)), min=1.0)
    target_contrast = (
        torch.sum(target * lesion, dim=(1, 2, 3, 4)) / lesion_count
        - torch.sum(target * shell, dim=(1, 2, 3, 4)) / shell_count
    )
    recon_contrast = (
        torch.sum(recon * lesion, dim=(1, 2, 3, 4)) / lesion_count
        - torch.sum(recon * shell, dim=(1, 2, 3, 4)) / shell_count
    )
    return F.l1_loss(recon_contrast, target_contrast)


def weighted_reconstruction_l1(
    recon: torch.Tensor,
    target: torch.Tensor,
    lesion: torch.Tensor,
    foreground: torch.Tensor,
    lesion_weight: float,
    foreground_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    weight = torch.ones_like(target)
    if foreground_weight > 0:
        weight = weight + foreground_weight * foreground
    if lesion_weight > 0:
        weight = weight + lesion_weight * lesion
    weighted_l1 = torch.mean(torch.abs(recon - target) * weight) / torch.mean(weight)
    global_l1 = F.l1_loss(recon, target)
    lesion_voxels = torch.sum(lesion)
    lesion_l1 = torch.sum(torch.abs(recon - target) * lesion) / torch.clamp(lesion_voxels, min=1.0)
    nonlesion = foreground * (1.0 - lesion)
    nonlesion_l1 = torch.sum(torch.abs(recon - target) * nonlesion) / torch.clamp(torch.sum(nonlesion), min=1.0)
    return weighted_l1, {
        "recon_l1": float(weighted_l1.detach()),
        "global_l1": float(global_l1.detach()),
        "lesion_l1": float(lesion_l1.detach()),
        "nonlesion_foreground_l1": float(nonlesion_l1.detach()),
    }


def vae_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    lesion: torch.Tensor,
    foreground: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, float]]:
    recon_loss, metrics = weighted_reconstruction_l1(
        recon,
        target,
        lesion,
        foreground,
        args.lesion_loss_weight,
        args.foreground_loss_weight,
    )
    grad = gradient_l1(recon, target)
    highfreq = high_frequency_l1(recon, target)
    boundary = lesion_boundary_l1(recon, target, lesion)
    contrast = lesion_contrast_l1(recon, target, lesion)
    kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    loss = (
        recon_loss
        + args.gradient_loss_weight * grad
        + args.high_frequency_loss_weight * highfreq
        + args.lesion_boundary_loss_weight * boundary
        + args.lesion_contrast_loss_weight * contrast
        + args.kl_weight * kl_loss
    )
    metrics.update(
        {
            "loss": float(loss.detach()),
            "gradient_l1": float(grad.detach()),
            "high_frequency_l1": float(highfreq.detach()),
            "lesion_boundary_l1": float(boundary.detach()),
            "lesion_contrast_l1": float(contrast.detach()),
            "kl": float(kl_loss.detach()),
        }
    )
    return loss, metrics


def mean_dict(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def run_epoch(model: VAE3D, loader: DataLoader, optimizer: torch.optim.Optimizer | None, device: torch.device, args: argparse.Namespace) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    metrics = []
    for batch in loader:
        image = batch["image"].to(device=device, dtype=torch.float32)
        lesion = batch["lesion"].to(device=device, dtype=torch.float32)
        foreground = batch["foreground"].to(device=device, dtype=torch.float32)
        with torch.set_grad_enabled(is_train):
            recon, mu, logvar = model.reconstruct(image, args.reconstruction_latent_source)
            loss, batch_metrics = vae_loss(recon, image, mu, logvar, lesion, foreground, args)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        metrics.append(batch_metrics)
    return mean_dict(metrics)


def save_reconstructions(model: VAE3D, loader: DataLoader, output_dir: Path, device: torch.device, max_cases: int) -> None:
    model.eval()
    saved = 0
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device=device, dtype=torch.float32)
            recon, _, _ = model.reconstruct(image, "mu")
            for i in range(image.shape[0]):
                if saved >= max_cases:
                    return
                subject_id = batch["subject_id"][i]
                dataset = batch["dataset"][i]
                write_nifti_float32(output_dir / f"{saved:03d}_{dataset}_{subject_id}_input.nii.gz", image[i, 0].cpu().numpy())
                write_nifti_float32(output_dir / f"{saved:03d}_{dataset}_{subject_id}_recon.nii.gz", recon[i, 0].cpu().numpy())
                saved += 1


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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_sanitize(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def load_warm_start(model: VAE3D, checkpoint_path: Path) -> None:
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    import pathlib

    original_posix_path = pathlib.PosixPath
    original_windows_path = pathlib.WindowsPath
    try:
        if os.name == "nt":
            pathlib.PosixPath = pathlib.WindowsPath
        else:
            pathlib.WindowsPath = pathlib.PosixPath
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
    finally:
        pathlib.PosixPath = original_posix_path
        pathlib.WindowsPath = original_windows_path

    state = checkpoint.get("model_state", checkpoint)
    current = model.state_dict()
    compatible = {}
    skipped = []
    for key, value in state.items():
        if key in current and tuple(current[key].shape) == tuple(value.shape):
            compatible[key] = value
        else:
            skipped.append(key)
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    print(f"[warm-start] loaded {checkpoint_path}", flush=True)
    print(f"[warm-start] compatible={len(compatible)} skipped_shape_or_missing={len(skipped)} missing={len(missing)} unexpected={len(unexpected)}", flush=True)


def sanitize_run_name(text: str) -> str:
    safe = []
    for char in text:
        if char.isalnum() or char in {"-", "_"}:
            safe.append(char)
        elif char in {",", ".", "/", "\\", " "}:
            safe.append("_")
    name = "".join(safe).strip("_")
    return name or "run"


def build_run_name(args: argparse.Namespace) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset_tag = sanitize_run_name(args.datasets)
    shape_tag = sanitize_run_name(args.target_shape)
    return (
        f"run_{timestamp}_{dataset_tag}_{shape_tag}_"
        f"bc{args.base_channels}_lc{args.latent_channels}_bs{args.batch_size}"
    )


def prepare_output_dir(args: argparse.Namespace) -> Path:
    base_output_dir = args.output_dir
    run_name = sanitize_run_name(args.run_name) if args.run_name else build_run_name(args)
    run_output_dir = base_output_dir / run_name
    if run_output_dir.exists() and not args.overwrite:
        raise RuntimeError(
            f"Output run directory already exists: {run_output_dir}. "
            "Choose a different --run-name or pass --overwrite intentionally."
        )
    run_output_dir.mkdir(parents=True, exist_ok=True)
    latest_path = base_output_dir / "latest_run.txt"
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path.write_text(str(run_output_dir).replace("\\", "/") + "\n", encoding="utf-8")
    return run_output_dir


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Step 8: train a compact 3D VAE for latent diffusion.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--run-name", type=str, default="", help="Optional run subdirectory name under --output-dir.")
    parser.add_argument("--overwrite", action="store_true", help="Allow writing into an existing run directory.")
    parser.add_argument("--datasets", type=str, default="BONBID_HIE", help="Comma-separated datasets, or all.")
    parser.add_argument("--splits", type=str, default="train,all", help="Comma-separated splits, or all.")
    parser.add_argument("--target-shape", type=str, default="128,128,128")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--kl-weight", type=float, default=1e-4)
    parser.add_argument("--lesion-loss-weight", type=float, default=0.0)
    parser.add_argument("--foreground-loss-weight", type=float, default=0.0)
    parser.add_argument("--gradient-loss-weight", type=float, default=0.0)
    parser.add_argument("--high-frequency-loss-weight", type=float, default=0.0)
    parser.add_argument("--lesion-boundary-loss-weight", type=float, default=0.0)
    parser.add_argument("--lesion-contrast-loss-weight", type=float, default=0.0)
    parser.add_argument("--reconstruction-latent-source", choices=["sample", "mu"], default="sample")
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--latent-channels", type=int, default=8)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20260617)
    parser.add_argument("--percentile-low", type=float, default=1.0)
    parser.add_argument("--percentile-high", type=float, default=99.0)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--max-recon-cases", type=int, default=4)
    parser.add_argument("--limit-cases", type=int, default=0)
    parser.add_argument("--warm-start-checkpoint", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def parse_shape(text: str) -> tuple[int, int, int]:
    parts = [int(part.strip()) for part in text.replace("x", ",").split(",") if part.strip()]
    if len(parts) != 3 or any(part <= 0 for part in parts):
        raise ValueError("--target-shape must contain three positive integers")
    if any(part % 8 != 0 for part in parts):
        raise ValueError("--target-shape dimensions must be divisible by 8")
    return tuple(parts)  # type: ignore[return-value]


def model_latent_shape(input_shape: tuple[int, int, int], base_channels: int, latent_channels: int) -> tuple[int, int, int, int]:
    return (
        latent_channels,
        input_shape[0] // 8,
        input_shape[1] // 8,
        input_shape[2] // 8,
    )


def main() -> None:
    args = make_parser().parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    target_shape = parse_shape(args.target_shape)
    print("[scheme] Step 8 3D VAE", flush=True)
    print(f"[scheme] run_name={args.run_name or '(auto)'} target_shape={target_shape}", flush=True)
    print(f"[scheme] base_channels={args.base_channels} latent_channels={args.latent_channels}", flush=True)
    print(f"[scheme] reconstruction_latent_source={args.reconstruction_latent_source}", flush=True)
    print(f"[scheme] epochs={args.epochs} batch_size={args.batch_size} learning_rate={args.learning_rate}", flush=True)
    print(
        "[scheme] loss_weights "
        f"lesion={args.lesion_loss_weight} foreground={args.foreground_loss_weight} "
        f"gradient={args.gradient_loss_weight} high_frequency={args.high_frequency_loss_weight} "
        f"lesion_boundary={args.lesion_boundary_loss_weight} "
        f"lesion_contrast={args.lesion_contrast_loss_weight} kl={args.kl_weight}",
        flush=True,
    )
    print(f"[scheme] warm_start_checkpoint={args.warm_start_checkpoint}", flush=True)
    print("[scheme] checkpoint_policy=best.pt by val_loss, best_lesion.pt by val_lesion_l1", flush=True)
    dataset_filter = parse_csv_set(args.datasets) or set()
    split_filter = parse_csv_set(args.splits)
    cases = load_metadata_cases(args.data_root, dataset_filter, split_filter)
    if args.limit_cases > 0:
        cases = cases[: args.limit_cases]
    if len(cases) < 2:
        raise RuntimeError(f"Need at least two MRI cases to train/validate VAE, found {len(cases)}")

    train_cases, val_cases = split_cases(cases, args.val_fraction, args.seed)
    run_output_dir = prepare_output_dir(args)
    write_json(
        run_output_dir / "run_config.json",
        {
            **vars(args),
            "data_root": str(args.data_root),
            "base_output_dir": str(args.output_dir),
            "run_output_dir": str(run_output_dir),
            "target_shape": target_shape,
            "train_cases": len(train_cases),
            "val_cases": len(val_cases),
            "latent_shape": model_latent_shape(target_shape, args.base_channels, args.latent_channels),
        },
    )

    train_ds = MRIVolumeDataset(train_cases, target_shape, args.percentile_low, args.percentile_high)
    val_ds = MRIVolumeDataset(val_cases, target_shape, args.percentile_low, args.percentile_high)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    device = torch.device(args.device)
    model = VAE3D(target_shape, args.base_channels, args.latent_channels).to(device)
    if args.warm_start_checkpoint:
        load_warm_start(model, args.warm_start_checkpoint)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    (run_output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_output_dir / "reconstructions").mkdir(parents=True, exist_ok=True)
    history = []
    best_val = math.inf
    best_lesion_val = math.inf

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, device, args)
        val_metrics = run_epoch(model, val_loader, None, device, args)
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train_metrics.items()}, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        print(
            f"[epoch {epoch:03d}] train_loss={row.get('train_loss', math.nan):.5f} "
            f"val_loss={row.get('val_loss', math.nan):.5f} "
            f"val_global_l1={row.get('val_global_l1', math.nan):.5f} "
            f"val_lesion_l1={row.get('val_lesion_l1', math.nan):.5f}",
            flush=True,
        )

        is_best = row.get("val_loss", math.inf) < best_val
        if is_best:
            best_val = row["val_loss"]
            print(f"[best] val_loss epoch={epoch} value={best_val:.6f} -> best.pt", flush=True)

        is_best_lesion = row.get("val_lesion_l1", math.inf) < best_lesion_val
        if is_best_lesion:
            best_lesion_val = row["val_lesion_l1"]
            print(f"[best] val_lesion_l1 epoch={epoch} value={best_lesion_val:.6f} -> best_lesion.pt", flush=True)

        checkpoint_names = []
        if is_best:
            checkpoint_names.append("best.pt")
        if is_best_lesion:
            checkpoint_names.append("best_lesion.pt")
        if epoch % args.save_every == 0 or epoch == args.epochs:
            checkpoint_names.append(f"epoch_{epoch:03d}.pt")

        if checkpoint_names:
            checkpoint = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "config": {**vars(args), "target_shape": target_shape},
                "metrics": row,
            }
            for name in dict.fromkeys(checkpoint_names):
                torch.save(checkpoint, run_output_dir / "checkpoints" / name)

        write_json(run_output_dir / "training_history.json", {"history": history})

    save_reconstructions(model, val_loader, run_output_dir / "reconstructions", device, args.max_recon_cases)


if __name__ == "__main__":
    main()
