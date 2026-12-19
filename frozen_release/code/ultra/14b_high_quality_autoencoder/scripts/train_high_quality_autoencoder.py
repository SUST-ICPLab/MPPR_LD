#!/usr/bin/env python
"""Step 14B: train a higher-quality 3D autoencoder/decoder.

This upgrades the Step 8 VAE objective with lesion-weighted reconstruction,
foreground weighting, and gradient preservation. The architecture deliberately
keeps the same spatial latent contract by default: 1x128x128x128 MRI ->
8x16x16x16 latent -> 1x128x128x128 MRI.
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
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


REPO_ROOT = Path(__file__).resolve().parents[4]
STEP8_DIR = REPO_ROOT / "code" / "step_8_3d_vae"
if str(STEP8_DIR) not in sys.path:
    sys.path.insert(0, str(STEP8_DIR))

from train_3d_vae import VAE3D, center_crop_or_pad, parse_shape, robust_normalize, write_nifti_float32  # noqa: E402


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
class HQCase:
    dataset: str
    subject_id: str
    split: str
    image_path: Path
    mask_path: Path | None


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


def resolve_path(path_text: str, data_root: Path, dataset_root: Path) -> Path:
    path = Path(path_text.strip().strip('"').replace("\\", "/"))
    candidates = [path]
    if not path.is_absolute():
        candidates.extend([Path.cwd() / path, data_root / path, dataset_root / path, data_root.parent / path])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return path


def parse_csv_set(text: str) -> set[str] | None:
    normalized = text.strip().lower()
    if normalized in {"all", "*"}:
        return None
    values = {part.strip() for part in text.split(",") if part.strip()}
    return values or None


def load_cases(data_root: Path, datasets: set[str], splits: set[str] | None) -> list[HQCase]:
    cases: list[HQCase] = []
    for dataset_dir in ("BONBID_HIE", "FeTA", "dHCP", "normal/dHCP", "abnormal/dHCP"):
        dataset_root = data_root / dataset_dir
        metadata_path = dataset_root / "metadata.csv"
        if not metadata_path.exists():
            continue
        with metadata_path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                dataset = row.get("dataset", dataset_dir).strip() or dataset_dir
                if datasets and dataset not in datasets and dataset_dir not in datasets:
                    continue
                split = row.get("split", "").strip().lower() or "all"
                if splits is not None and split not in splits and split != "all":
                    continue
                image_text = row.get("image_path", "").strip()
                subject_id = row.get("subject_id", "").strip()
                if not image_text or not subject_id:
                    continue
                image_path = resolve_path(image_text, data_root, dataset_root)
                mask_text = row.get("mask_path", "").strip()
                mask_path = resolve_path(mask_text, data_root, dataset_root) if mask_text else None
                if image_path.exists():
                    cases.append(HQCase(dataset=dataset, subject_id=subject_id, split=split, image_path=image_path, mask_path=mask_path if mask_path and mask_path.exists() else None))
    return cases


class HQAutoencoderDataset(Dataset):
    def __init__(self, cases: list[HQCase], target_shape: tuple[int, int, int], percentile_low: float, percentile_high: float):
        self.cases = cases
        self.target_shape = target_shape
        self.percentile_low = percentile_low
        self.percentile_high = percentile_high

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, index: int) -> dict[str, Any]:
        case = self.cases[index]
        image = read_nifti(case.image_path)
        image = robust_normalize(image, self.percentile_low, self.percentile_high)
        image = center_crop_or_pad(image, self.target_shape)
        if case.mask_path is not None:
            lesion = center_crop_or_pad((read_nifti(case.mask_path) > 0).astype(np.float32), self.target_shape)
        else:
            lesion = np.zeros(self.target_shape, dtype=np.float32)
        foreground = (image > -0.95).astype(np.float32)
        return {
            "image": torch.from_numpy(image[None, ...]),
            "lesion": torch.from_numpy(lesion[None, ...]),
            "foreground": torch.from_numpy(foreground[None, ...]),
            "subject_id": case.subject_id,
            "dataset": case.dataset,
        }


def split_cases(cases: list[HQCase], val_fraction: float, seed: int) -> tuple[list[HQCase], list[HQCase]]:
    rng = random.Random(seed)
    shuffled = list(cases)
    rng.shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * val_fraction))) if len(shuffled) > 1 else 0
    return shuffled[val_count:], shuffled[:val_count]


def gradient_l1(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    losses = []
    for dim in (2, 3, 4):
        recon_grad = recon.diff(dim=dim)
        target_grad = target.diff(dim=dim)
        losses.append(F.l1_loss(recon_grad, target_grad))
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
    boundary_voxels = torch.sum(boundary)
    return torch.sum(torch.abs(recon - target) * boundary) / torch.clamp(boundary_voxels, min=1.0)


def weighted_reconstruction_loss(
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
        "weighted_l1": float(weighted_l1.detach()),
        "global_l1": float(global_l1.detach()),
        "lesion_l1": float(lesion_l1.detach()),
        "nonlesion_foreground_l1": float(nonlesion_l1.detach()),
    }


def vae_hq_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    lesion: torch.Tensor,
    foreground: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, float]]:
    recon_loss, metrics = weighted_reconstruction_loss(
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
    kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    loss = (
        recon_loss
        + args.gradient_loss_weight * grad
        + args.high_frequency_loss_weight * highfreq
        + args.lesion_boundary_loss_weight * boundary
        + args.kl_weight * kl
    )
    metrics.update(
        {
            "loss": float(loss.detach()),
            "gradient_l1": float(grad.detach()),
            "high_frequency_l1": float(highfreq.detach()),
            "lesion_boundary_l1": float(boundary.detach()),
            "kl": float(kl.detach()),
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
    rows = []
    for batch in loader:
        image = batch["image"].to(device=device, dtype=torch.float32)
        lesion = batch["lesion"].to(device=device, dtype=torch.float32)
        foreground = batch["foreground"].to(device=device, dtype=torch.float32)
        with torch.set_grad_enabled(is_train):
            mu, logvar = model.encode(image)
            if args.reconstruction_latent_source == "sample":
                latent = model.reparameterize(mu, logvar)
            else:
                latent = mu
            recon = model.decode(latent)
            loss, metrics = vae_hq_loss(recon, image, mu, logvar, lesion, foreground, args)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
        rows.append(metrics)
    return mean_dict(rows)


def save_reconstructions(model: VAE3D, loader: DataLoader, output_dir: Path, device: torch.device, max_cases: int, latent_source: str) -> None:
    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device=device, dtype=torch.float32)
            mu, logvar = model.encode(image)
            if latent_source == "sample":
                latent = model.reparameterize(mu, logvar)
            else:
                latent = mu
            recon = model.decode(latent)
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


def sanitize_run_name(text: str) -> str:
    safe = []
    for char in text:
        if char.isalnum() or char in {"-", "_"}:
            safe.append(char)
        elif char in {",", ".", "/", "\\", " "}:
            safe.append("_")
    return "".join(safe).strip("_") or "run"


def prepare_run_dir(args: argparse.Namespace) -> Path:
    run_name = sanitize_run_name(args.run_name) if args.run_name else f"hq_autoencoder_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = args.output_dir / run_name
    if run_dir.exists() and not args.overwrite:
        raise RuntimeError(f"Run directory already exists: {run_dir}. Use --overwrite or choose another --run-name.")
    run_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "latest_run.txt").write_text(str(run_dir).replace("\\", "/") + "\n", encoding="utf-8")
    return run_dir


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
    print(f"[warm-start] loaded {checkpoint_path}")
    print(f"[warm-start] compatible={len(compatible)} skipped_shape_or_missing={len(skipped)} missing={len(missing)} unexpected={len(unexpected)}")


def model_latent_shape(target_shape: tuple[int, int, int], latent_channels: int) -> tuple[int, int, int, int]:
    return (latent_channels, target_shape[0] // 8, target_shape[1] // 8, target_shape[2] // 8)


def print_training_scheme(args: argparse.Namespace, target_shape: tuple[int, int, int]) -> None:
    print("[scheme] Step 14B high-quality autoencoder", flush=True)
    print(f"[scheme] run_name={args.run_name or '(auto)'}", flush=True)
    print(f"[scheme] target_shape={target_shape} base_channels={args.base_channels} latent_channels={args.latent_channels}", flush=True)
    print(f"[scheme] reconstruction_latent_source={args.reconstruction_latent_source}", flush=True)
    print(
        "[scheme] loss_weights "
        f"lesion={args.lesion_loss_weight} foreground={args.foreground_loss_weight} "
        f"gradient={args.gradient_loss_weight} high_frequency={args.high_frequency_loss_weight} "
        f"lesion_boundary={args.lesion_boundary_loss_weight} "
        f"kl={args.kl_weight}",
        flush=True,
    )
    print(f"[scheme] warm_start_checkpoint={args.warm_start_checkpoint}", flush=True)
    print(f"[scheme] epochs={args.epochs} batch_size={args.batch_size} learning_rate={args.learning_rate}", flush=True)
    print("[scheme] checkpoint_policy=best.pt by val_loss, best_lesion.pt by val_lesion_l1", flush=True)


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    target_shape = parse_shape(args.target_shape)
    print_training_scheme(args, target_shape)
    datasets = parse_csv_set(args.datasets) or set()
    splits = parse_csv_set(args.splits)
    cases = load_cases(args.data_root, datasets, splits)
    if args.limit_cases > 0:
        cases = cases[: args.limit_cases]
    if len(cases) < 2:
        raise RuntimeError(f"Need at least two cases, found {len(cases)}")

    train_cases, val_cases = split_cases(cases, args.val_fraction, args.seed)
    run_dir = prepare_run_dir(args)
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_ds = HQAutoencoderDataset(train_cases, target_shape, args.percentile_low, args.percentile_high)
    val_ds = HQAutoencoderDataset(val_cases, target_shape, args.percentile_low, args.percentile_high)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=args.device.startswith("cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=args.device.startswith("cuda"))

    device = torch.device(args.device)
    model = VAE3D(target_shape, args.base_channels, args.latent_channels).to(device)
    if args.warm_start_checkpoint:
        load_warm_start(model, args.warm_start_checkpoint)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    config = {
        **vars(args),
        "target_shape": target_shape,
        "train_cases": len(train_cases),
        "val_cases": len(val_cases),
        "latent_shape": model_latent_shape(target_shape, args.latent_channels),
        "objective": "weighted_l1 + gradient_l1 + high_frequency_l1 + kl",
    }
    write_json(run_dir / "run_config.json", config)

    history = []
    best_val = math.inf
    best_lesion_val = math.inf
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, device, args)
        val_metrics = run_epoch(model, val_loader, None, device, args)
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train_metrics.items()}, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        print(
            f"[epoch {epoch:04d}] train_loss={row['train_loss']:.6f} "
            f"val_loss={row['val_loss']:.6f} val_global_l1={row['val_global_l1']:.6f} "
            f"val_lesion_l1={row['val_lesion_l1']:.6f}",
            flush=True,
        )

        is_best = row["val_loss"] < best_val
        if is_best:
            best_val = row["val_loss"]
            print(f"[best] val_loss epoch={epoch} value={best_val:.6f} -> best.pt", flush=True)

        is_best_lesion = row["val_lesion_l1"] < best_lesion_val
        if is_best_lesion:
            best_lesion_val = row["val_lesion_l1"]
            print(f"[best] val_lesion_l1 epoch={epoch} value={best_lesion_val:.6f} -> best_lesion.pt", flush=True)

        checkpoint_names = []
        if is_best:
            checkpoint_names.append("best.pt")
        if is_best_lesion:
            checkpoint_names.append("best_lesion.pt")
        if epoch % args.save_every == 0 or epoch == args.epochs:
            checkpoint_names.append(f"epoch_{epoch:04d}.pt")

        if checkpoint_names:
            checkpoint_payload = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "model_config": {
                    "target_shape": list(target_shape),
                    "base_channels": args.base_channels,
                    "latent_channels": args.latent_channels,
                    "architecture": "Step8 VAE3D compatible",
                },
                "metrics": row,
                "config": config,
            }
            for name in dict.fromkeys(checkpoint_names):
                torch.save(checkpoint_payload, checkpoint_dir / name)
        write_json(run_dir / "training_history.json", {"history": history})

    save_reconstructions(model, val_loader, run_dir / "reconstructions", device, args.max_recon_cases, args.reconstruction_latent_source)
    print(f"[done] wrote Step 14B run to {run_dir}")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Step 14B high-quality 3D autoencoder.")
    parser.add_argument("--data-root", type=Path, default=Path("data-new"))
    parser.add_argument("--output-dir", type=Path, default=Path("code/ultra/14b_high_quality_autoencoder/outputs"))
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--datasets", type=str, default="BONBID_HIE")
    parser.add_argument("--splits", type=str, default="train")
    parser.add_argument("--target-shape", type=str, default="128,128,128")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=8e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--kl-weight", type=float, default=5e-5)
    parser.add_argument("--lesion-loss-weight", type=float, default=4.0)
    parser.add_argument("--foreground-loss-weight", type=float, default=0.5)
    parser.add_argument("--gradient-loss-weight", type=float, default=0.5)
    parser.add_argument("--high-frequency-loss-weight", type=float, default=0.25)
    parser.add_argument("--lesion-boundary-loss-weight", type=float, default=0.0)
    parser.add_argument("--reconstruction-latent-source", choices=["sample", "mu"], default="sample")
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--latent-channels", type=int, default=8)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20260625)
    parser.add_argument("--percentile-low", type=float, default=1.0)
    parser.add_argument("--percentile-high", type=float, default=99.0)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--max-recon-cases", type=int, default=8)
    parser.add_argument("--limit-cases", type=int, default=0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--warm-start-checkpoint", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main() -> None:
    args = make_parser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
