#!/usr/bin/env python
"""Train the controlled Step 14C high-resolution autoencoder ablation.

The only primary architectural variable between the low-resolution control and
the high-resolution candidate is the spatial latent contract:

    control:  1x128^3 -> 8x16^3 -> 1x128^3
    candidate: 1x128^3 -> 4x32^3 -> 1x128^3

Both runs use the same fixed subject split, deterministic mu reconstruction,
loss terms, optimizer, seed, and early-stopping policy.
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


REPO_ROOT = Path(__file__).resolve().parents[4]
NIFTI_DTYPES = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64, 256: np.int8, 512: np.uint16, 768: np.uint32}


@dataclass
class Case:
    dataset: str
    subject_id: str
    image_path: Path
    mask_path: Path | None
    split: str


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def open_binary(path: Path) -> bytes:
    return gzip.open(path, "rb").read() if path.suffix == ".gz" else path.read_bytes()


def read_nifti(path: Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    raw = open_binary(path)
    if len(raw) < 352:
        raise ValueError(f"NIfTI is too small: {path}")
    le, be = struct.unpack("<i", raw[:4])[0], struct.unpack(">i", raw[:4])[0]
    endian = "<" if le == 348 else ">" if be == 348 else None
    if endian is None:
        raise ValueError(f"Invalid NIfTI header: {path}")
    dim = struct.unpack(endian + "8h", raw[40:56])
    shape = tuple(int(value) for value in dim[1:4])
    datatype = struct.unpack(endian + "h", raw[70:72])[0]
    bitpix = struct.unpack(endian + "h", raw[72:74])[0]
    pixdim = struct.unpack(endian + "8f", raw[76:108])
    offset = int(round(struct.unpack(endian + "f", raw[108:112])[0]))
    slope = struct.unpack(endian + "f", raw[112:116])[0]
    intercept = struct.unpack(endian + "f", raw[116:120])[0]
    if datatype not in NIFTI_DTYPES:
        raise ValueError(f"Unsupported NIfTI datatype {datatype}: {path}")
    dtype = np.dtype(NIFTI_DTYPES[datatype]).newbyteorder(endian)
    count = math.prod(shape)
    payload = raw[offset : offset + count * (bitpix // 8)]
    array = np.frombuffer(payload, dtype=dtype, count=count).reshape(shape, order="F").astype(np.float32)
    if slope not in (0.0, 1.0) and np.isfinite(slope):
        array = array * slope + intercept
    elif intercept != 0.0:
        array = array + intercept
    spacing = tuple(float(abs(value)) if abs(value) > 0 else 1.0 for value in pixdim[1:4])
    return array, spacing


def write_nifti_float32(path: Path, array: np.ndarray, spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(array, dtype=np.float32)
    header = bytearray(348)
    struct.pack_into("<i", header, 0, 348)
    struct.pack_into("<8h", header, 40, 3, array.shape[0], array.shape[1], array.shape[2], 1, 1, 1, 1)
    struct.pack_into("<h", header, 70, 16)
    struct.pack_into("<h", header, 72, 32)
    struct.pack_into("<8f", header, 76, 0.0, *spacing, 0.0, 0.0, 0.0, 0.0)
    struct.pack_into("<f", header, 108, 352.0)
    struct.pack_into("<f", header, 112, 1.0)
    struct.pack_into("<f", header, 116, 0.0)
    header[344:348] = b"n+1\0"
    with gzip.open(path, "wb") as handle:
        handle.write(bytes(header) + b"\0\0\0\0" + array.tobytes(order="F"))


def resolve_path(text: str, data_root: Path, dataset_root: Path) -> Path:
    raw = Path(str(text).strip().strip('"').replace("\\", "/"))
    candidates = [raw]
    if not raw.is_absolute():
        candidates.extend([Path.cwd() / raw, REPO_ROOT / raw, data_root / raw, dataset_root / raw, data_root.parent / raw])
    lowered = str(raw).lower().replace("\\", "/")
    for marker in ("data-new/", "code/"):
        index = lowered.find(marker)
        if index >= 0:
            candidates.append(REPO_ROOT / str(raw).replace("\\", "/")[index:])
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return raw


def center_crop_or_pad(array: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
    result = np.zeros(target_shape, dtype=array.dtype)
    source_slices, target_slices = [], []
    for source_size, target_size in zip(array.shape, target_shape):
        if source_size >= target_size:
            start = (source_size - target_size) // 2
            source_slices.append(slice(start, start + target_size))
            target_slices.append(slice(0, target_size))
        else:
            start = (target_size - source_size) // 2
            source_slices.append(slice(0, source_size))
            target_slices.append(slice(start, start + source_size))
    result[tuple(target_slices)] = array[tuple(source_slices)]
    return result


def robust_normalize(array: np.ndarray, low: float, high: float) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return np.zeros_like(array)
    lo, hi = np.percentile(finite, [low, high])
    if hi <= lo or not np.isfinite(hi - lo):
        return np.zeros_like(array)
    array = np.nan_to_num(array, nan=float(lo), posinf=float(hi), neginf=float(lo))
    return (np.clip(array, lo, hi) - lo) / (hi - lo) * 2.0 - 1.0


def load_cases(data_root: Path, metadata_path: Path, split_path: Path) -> list[Case]:
    split_rows = {row["subject_id"]: row["split"] for row in read_csv(split_path)}
    cases = []
    for row in read_csv(metadata_path):
        subject_id = row.get("subject_id", "").strip()
        if subject_id not in split_rows:
            continue
        dataset = row.get("dataset", "BONBID_HIE").strip() or "BONBID_HIE"
        dataset_root = data_root / dataset
        image_path = resolve_path(row.get("image_path", ""), data_root, dataset_root)
        mask_text = row.get("mask_path", "").strip()
        mask_path = resolve_path(mask_text, data_root, dataset_root) if mask_text else None
        if image_path.exists() and mask_path is not None and mask_path.exists():
            cases.append(Case(dataset, subject_id, image_path, mask_path, split_rows[subject_id]))
    if len(cases) != len(split_rows):
        missing = sorted(set(split_rows) - {case.subject_id for case in cases})
        raise RuntimeError(f"Could not resolve all split subjects; missing={missing}")
    return sorted(cases, key=lambda case: case.subject_id)


class Dataset3D(Dataset):
    def __init__(self, cases: list[Case], target_shape: tuple[int, int, int], low: float, high: float):
        self.cases, self.target_shape, self.low, self.high = cases, target_shape, low, high

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, index: int) -> dict[str, Any]:
        case = self.cases[index]
        image, spacing = read_nifti(case.image_path)
        image = center_crop_or_pad(robust_normalize(image, self.low, self.high), self.target_shape).astype(np.float32)
        mask, _ = read_nifti(case.mask_path)  # type: ignore[arg-type]
        lesion = center_crop_or_pad((mask > 0).astype(np.float32), self.target_shape)
        foreground = (image > -0.95).astype(np.float32)
        return {
            "image": torch.from_numpy(image[None]),
            "lesion": torch.from_numpy(lesion[None]),
            "foreground": torch.from_numpy(foreground[None]),
            "subject_id": case.subject_id,
            "spacing": torch.tensor(spacing, dtype=torch.float32),
        }


def group_count(channels: int) -> int:
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return groups


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.block(value)


class ResizeConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = ConvBlock(in_channels, out_channels)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = F.interpolate(value, scale_factor=2.0, mode="trilinear", align_corners=False)
        return self.block(value)


class HighResAutoencoder(nn.Module):
    def __init__(self, input_shape: tuple[int, int, int], base_channels: int, latent_channels: int, spatial_downsample: int):
        super().__init__()
        if spatial_downsample not in (2, 4, 8) or any(size % spatial_downsample for size in input_shape):
            raise ValueError("spatial_downsample must be 2, 4, or 8 and divide every input dimension")
        self.input_shape = input_shape
        self.base_channels = base_channels
        self.latent_channels = latent_channels
        self.spatial_downsample = spatial_downsample
        levels = int(math.log2(spatial_downsample))
        encoder_layers: list[nn.Module] = [ConvBlock(1, base_channels)]
        channels = base_channels
        for _ in range(levels):
            encoder_layers.append(ConvBlock(channels, channels * 2, stride=2))
            channels *= 2
        self.encoder = nn.Sequential(*encoder_layers)
        self.conv_mu = nn.Conv3d(channels, latent_channels, 1)
        self.conv_logvar = nn.Conv3d(channels, latent_channels, 1)
        self.conv_decode = nn.Conv3d(latent_channels, channels, 1)
        decoder_layers: list[nn.Module] = [ConvBlock(channels, channels)]
        for _ in range(levels):
            decoder_layers.append(ResizeConvBlock(channels, channels // 2))
            channels //= 2
        decoder_layers.extend([nn.Conv3d(channels, 1, 3, padding=1), nn.Tanh()])
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(value)
        return self.conv_mu(features), self.conv_logvar(features)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.conv_decode(latent))[..., : self.input_shape[0], : self.input_shape[1], : self.input_shape[2]]

    def reconstruct(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(value)
        return self.decode(mu), mu, logvar


def gradient_l1(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.stack([F.l1_loss(recon.diff(dim=axis), target.diff(dim=axis)) for axis in (2, 3, 4)]).mean()


def high_frequency_l1(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    recon_blur = F.avg_pool3d(recon, 3, 1, 1)
    target_blur = F.avg_pool3d(target, 3, 1, 1)
    return F.l1_loss(recon - recon_blur, target - target_blur)


def lesion_boundary_l1(recon: torch.Tensor, target: torch.Tensor, lesion: torch.Tensor) -> torch.Tensor:
    if float(lesion.sum().detach()) <= 0:
        return recon.new_tensor(0.0)
    lesion = (lesion > 0.5).to(recon.dtype)
    dilated = F.max_pool3d(lesion, 3, 1, 1)
    eroded = 1.0 - F.max_pool3d(1.0 - lesion, 3, 1, 1)
    boundary = torch.clamp(dilated - eroded, 0.0, 1.0)
    return (torch.abs(recon - target) * boundary).sum() / boundary.sum().clamp_min(1.0)


def lesion_contrast_l1(recon: torch.Tensor, target: torch.Tensor, lesion: torch.Tensor) -> torch.Tensor:
    if float(lesion.sum().detach()) <= 0:
        return recon.new_tensor(0.0)
    lesion = (lesion > 0.5).to(recon.dtype)
    shell = (F.max_pool3d(lesion, 7, 1, 3) - lesion).clamp(0.0, 1.0)
    lesion_count = lesion.sum((1, 2, 3, 4)).clamp_min(1.0)
    shell_count = shell.sum((1, 2, 3, 4)).clamp_min(1.0)
    target_delta = (target * lesion).sum((1, 2, 3, 4)) / lesion_count - (target * shell).sum((1, 2, 3, 4)) / shell_count
    recon_delta = (recon * lesion).sum((1, 2, 3, 4)) / lesion_count - (recon * shell).sum((1, 2, 3, 4)) / shell_count
    return F.l1_loss(recon_delta, target_delta)


def loss_fn(recon: torch.Tensor, target: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, lesion: torch.Tensor, foreground: torch.Tensor, args: argparse.Namespace) -> tuple[torch.Tensor, dict[str, float]]:
    weight = 1.0 + args.foreground_loss_weight * foreground + args.lesion_loss_weight * lesion
    weighted_l1 = (torch.abs(recon - target) * weight).mean() / weight.mean()
    global_l1 = F.l1_loss(recon, target)
    lesion_l1 = (torch.abs(recon - target) * lesion).sum() / lesion.sum().clamp_min(1.0)
    nonlesion = foreground * (1.0 - lesion)
    nonlesion_l1 = (torch.abs(recon - target) * nonlesion).sum() / nonlesion.sum().clamp_min(1.0)
    grad = gradient_l1(recon, target)
    highfreq = high_frequency_l1(recon, target)
    boundary = lesion_boundary_l1(recon, target, lesion)
    contrast = lesion_contrast_l1(recon, target, lesion)
    kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    total = weighted_l1 + args.gradient_loss_weight * grad + args.high_frequency_loss_weight * highfreq + args.lesion_boundary_loss_weight * boundary + args.lesion_contrast_loss_weight * contrast + args.kl_weight * kl
    metrics = {
        "loss": float(total.detach()), "global_l1": float(global_l1.detach()), "lesion_l1": float(lesion_l1.detach()),
        "nonlesion_foreground_l1": float(nonlesion_l1.detach()), "gradient_l1": float(grad.detach()),
        "high_frequency_l1": float(highfreq.detach()), "lesion_boundary_l1": float(boundary.detach()),
        "lesion_contrast_l1": float(contrast.detach()), "kl": float(kl.detach()),
    }
    return total, metrics


def mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]} if rows else {}


def run_epoch(model: HighResAutoencoder, loader: DataLoader, optimizer: torch.optim.Optimizer | None, device: torch.device, args: argparse.Namespace, scaler: Any) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    rows = []
    accumulation_steps = args.gradient_accumulation_steps if training else 1
    if training:
        optimizer.zero_grad(set_to_none=True)
    for batch_index, batch in enumerate(loader):
        image = batch["image"].to(device, non_blocking=True).float()
        lesion = batch["lesion"].to(device, non_blocking=True).float()
        foreground = batch["foreground"].to(device, non_blocking=True).float()
        with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
            recon, mu, logvar = model.reconstruct(image)
            loss, metrics = loss_fn(recon, image, mu, logvar, lesion, foreground, args)
        if training:
            group_start = (batch_index // accumulation_steps) * accumulation_steps
            group_size = min(accumulation_steps, len(loader) - group_start)
            scaler.scale(loss / group_size).backward()
            if (batch_index + 1) % accumulation_steps == 0 or batch_index + 1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        rows.append(metrics)
    return mean_metrics(rows)


def save_checkpoint(path: Path, model: HighResAutoencoder, optimizer: torch.optim.Optimizer, epoch: int, metrics: dict[str, float], args: argparse.Namespace, subjects: dict[str, list[str]]) -> None:
    parameter_count = int(sum(parameter.numel() for parameter in model.parameters()))
    torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(), "metrics": metrics, "model_config": {"input_shape": list(args.target_shape), "base_channels": args.base_channels, "latent_channels": args.latent_channels, "spatial_downsample": args.spatial_downsample, "parameter_count": parameter_count}, "config": {**vars(args), "subjects": subjects, "parameter_count": parameter_count, "effective_batch_size": args.batch_size * args.gradient_accumulation_steps}}, path)


def run(args: argparse.Namespace) -> None:
    if args.gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be at least 1")
    planned_contracts = {(8, 8), (4, 1), (4, 4), (2, 1), (2, 2)}
    if (args.spatial_downsample, args.latent_channels) not in planned_contracts:
        print(f"[warning] Non-standard ablation contract: downsample={args.spatial_downsample}, channels={args.latent_channels}.", flush=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)

    target_shape = tuple(args.target_shape)
    cases = load_cases(args.data_root, args.metadata, args.split_manifest)
    by_split = {split: [case for case in cases if case.split == split] for split in ("train", "val", "test")}
    if any(not by_split[split] for split in by_split):
        raise RuntimeError({split: len(values) for split, values in by_split.items()})
    expected_counts = {"train": 56, "val": 10, "test": 16}
    actual_counts = {split: len(values) for split, values in by_split.items()}
    if actual_counts != expected_counts and not args.allow_nonstandard_split:
        raise RuntimeError(f"The fixed autoencoder ablation requires Step18 split counts {expected_counts}; got {actual_counts}. Use --allow-nonstandard-split only for a deliberate diagnostic run.")
    output_dir = args.output_dir / args.run_name
    if output_dir.exists() and not args.overwrite:
        raise RuntimeError(f"Run exists: {output_dir}. Choose another --run-name or use --overwrite.")
    output_dir.mkdir(parents=True, exist_ok=True)
    train_loader = DataLoader(Dataset3D(by_split["train"], target_shape, args.percentile_low, args.percentile_high), batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=args.device.startswith("cuda"))
    val_loader = DataLoader(Dataset3D(by_split["val"], target_shape, args.percentile_low, args.percentile_high), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=args.device.startswith("cuda"))
    device = torch.device(args.device)
    model = HighResAutoencoder(target_shape, args.base_channels, args.latent_channels, args.spatial_downsample).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp and device.type == "cuda") if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")
    subjects = {split: [case.subject_id for case in values] for split, values in by_split.items()}
    parameter_count = int(sum(parameter.numel() for parameter in model.parameters()))
    config = {**vars(args), "target_shape": list(target_shape), "latent_shape": [args.latent_channels, *(size // args.spatial_downsample for size in target_shape)], "subjects": subjects, "parameter_count": parameter_count, "effective_batch_size": args.batch_size * args.gradient_accumulation_steps, "objective": "weighted_l1 + gradient_l1 + high_frequency_l1 + lesion_boundary_l1 + lesion_contrast_l1 + kl"}
    write_json(output_dir / "run_config.json", config)
    history = []
    best_val = math.inf
    best_lesion = math.inf
    best_epoch = 0
    stale = 0
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, device, args, scaler)
        with torch.no_grad():
            val_metrics = run_epoch(model, val_loader, None, device, args, scaler)
        row = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(row)
        print(f"[epoch {epoch:03d}] train_loss={train_metrics.get('loss', math.nan):.6f} val_loss={val_metrics.get('loss', math.nan):.6f} val_lesion={val_metrics.get('lesion_l1', math.nan):.6f}", flush=True)
        if val_metrics["loss"] < best_val - args.min_delta:
            best_val = val_metrics["loss"]
            best_epoch = epoch
            stale = 0
            save_checkpoint(output_dir / "best.pt", model, optimizer, epoch, val_metrics, args, subjects)
        else:
            stale += 1
        if val_metrics["lesion_l1"] < best_lesion:
            best_lesion = val_metrics["lesion_l1"]
            save_checkpoint(output_dir / "best_lesion.pt", model, optimizer, epoch, val_metrics, args, subjects)
        if stale >= args.patience:
            print(f"[early-stop] epoch={epoch} best_epoch={best_epoch}", flush=True)
            break
    write_json(output_dir / "training_history.json", history)
    write_json(output_dir / "training_summary.json", {"best_epoch": best_epoch, "best_val_loss": best_val, "best_val_lesion_l1": best_lesion, "epochs_completed": len(history), "subjects": subjects})
    print(f"[done] autoencoder training: {output_dir}", flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Train a fixed-split spatial-latent autoencoder ablation.")
    result.add_argument("--run-name", required=True)
    result.add_argument("--data-root", type=Path, default=REPO_ROOT / "data-new")
    result.add_argument("--metadata", type=Path, default=REPO_ROOT / "data-new/BONBID_HIE/metadata.csv")
    result.add_argument("--split-manifest", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, default=REPO_ROOT / "code/ultra/14c_high_resolution_autoencoder/outputs")
    result.add_argument("--spatial-downsample", type=int, choices=(2, 4, 8), required=True)
    result.add_argument("--latent-channels", type=int, required=True)
    result.add_argument("--base-channels", type=int, default=24)
    result.add_argument("--target-shape", type=int, nargs=3, default=(128, 128, 128))
    result.add_argument("--epochs", type=int, default=80)
    result.add_argument("--patience", type=int, default=20)
    result.add_argument("--min-delta", type=float, default=1e-5)
    result.add_argument("--batch-size", type=int, default=1)
    result.add_argument("--gradient-accumulation-steps", type=int, default=1)
    result.add_argument("--learning-rate", type=float, default=1e-4)
    result.add_argument("--weight-decay", type=float, default=1e-4)
    result.add_argument("--lesion-loss-weight", type=float, default=4.0)
    result.add_argument("--foreground-loss-weight", type=float, default=0.5)
    result.add_argument("--gradient-loss-weight", type=float, default=1.0)
    result.add_argument("--high-frequency-loss-weight", type=float, default=0.75)
    result.add_argument("--lesion-boundary-loss-weight", type=float, default=0.15)
    result.add_argument("--lesion-contrast-loss-weight", type=float, default=0.5)
    result.add_argument("--kl-weight", type=float, default=1e-5)
    result.add_argument("--percentile-low", type=float, default=1.0)
    result.add_argument("--percentile-high", type=float, default=99.0)
    result.add_argument("--grad-clip", type=float, default=1.0)
    result.add_argument("--num-workers", type=int, default=0)
    result.add_argument("--seed", type=int, default=20260721)
    result.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    result.add_argument("--amp", action="store_true", default=True)
    result.add_argument("--no-amp", dest="amp", action="store_false")
    result.add_argument("--deterministic", action="store_true", default=True)
    result.add_argument("--non-deterministic", dest="deterministic", action="store_false")
    result.add_argument("--overwrite", action="store_true")
    result.add_argument("--allow-nonstandard-split", action="store_true")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
