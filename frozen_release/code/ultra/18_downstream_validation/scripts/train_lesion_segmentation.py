#!/usr/bin/env python
"""Train and evaluate a compact 3D U-Net for Step 18 downstream validation."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import random
import struct
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset, RandomSampler
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("PyTorch is required for Step18 training. Run this on the CUDA training environment.") from exc

try:
    from scipy import ndimage
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("SciPy is required for connected-component and HD95 metrics.") from exc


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
PROJECT_ROOT = Path(__file__).resolve().parents[4]


@dataclass
class Volume:
    data: np.ndarray
    spacing: tuple[float, float, float]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def read_nifti(path: Path) -> Volume:
    raw = gzip.open(path, "rb").read() if path.suffix == ".gz" else path.read_bytes()
    if len(raw) < 352:
        raise ValueError(f"Invalid or empty NIfTI: {path}")
    little = struct.unpack("<i", raw[:4])[0]
    big = struct.unpack(">i", raw[:4])[0]
    endian = "<" if little == 348 else ">" if big == 348 else None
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
    data = np.frombuffer(payload, dtype=dtype, count=count).reshape(shape, order="F").astype(np.float32)
    if slope not in (0.0, 1.0) and math.isfinite(slope):
        data = data * slope + intercept
    elif intercept != 0.0:
        data = data + intercept
    spacing = tuple(float(abs(value)) if abs(value) > 0 else 1.0 for value in pixdim[1:4])
    return Volume(data=data, spacing=spacing)


def center_crop_or_pad(data: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
    result = np.zeros(target_shape, dtype=data.dtype)
    source_slices = []
    target_slices = []
    for source_size, target_size in zip(data.shape, target_shape):
        if source_size >= target_size:
            start = (source_size - target_size) // 2
            source_slices.append(slice(start, start + target_size))
            target_slices.append(slice(0, target_size))
        else:
            start = (target_size - source_size) // 2
            source_slices.append(slice(0, source_size))
            target_slices.append(slice(start, start + source_size))
    result[tuple(target_slices)] = data[tuple(source_slices)]
    return result


def robust_normalize(data: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    array = np.asarray(data, dtype=np.float32)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return np.zeros_like(array)
    lo, hi = np.percentile(finite, [low, high])
    if not np.isfinite(hi - lo) or hi <= lo:
        return np.zeros_like(array)
    array = np.nan_to_num(array, nan=float(lo), posinf=float(hi), neginf=float(lo))
    array = np.clip(array, lo, hi)
    return ((array - lo) / (hi - lo) * 2.0 - 1.0).astype(np.float32)


class VolumeCache:
    def __init__(self, maximum: int):
        self.maximum = maximum
        self.items: OrderedDict[str, Volume] = OrderedDict()

    def get(self, path: Path) -> Volume:
        key = str(path)
        if key in self.items:
            value = self.items.pop(key)
            self.items[key] = value
            return value
        value = read_nifti(path)
        if self.maximum > 0:
            self.items[key] = value
            while len(self.items) > self.maximum:
                self.items.popitem(last=False)
        return value


class LesionDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], target_shape: tuple[int, int, int], training: bool, online_augmentation: bool, seed: int, cache_size: int):
        self.rows = rows
        self.target_shape = target_shape
        self.training = training
        self.online_augmentation = online_augmentation
        self.seed = seed
        self.cache = VolumeCache(cache_size)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        image_path = Path(row["image_path"])
        mask_path = Path(row["mask_path"])
        if not image_path.is_absolute():
            image_path = PROJECT_ROOT / image_path
        if not mask_path.is_absolute():
            mask_path = PROJECT_ROOT / mask_path
        image_volume = self.cache.get(image_path)
        mask_volume = self.cache.get(mask_path)
        image = center_crop_or_pad(image_volume.data, self.target_shape)
        mask = center_crop_or_pad(mask_volume.data, self.target_shape) > 0.5
        image = robust_normalize(image)
        if self.training and self.online_augmentation:
            rng = random.Random(random.getrandbits(63) ^ self.seed ^ (index * 1009))
            for axis in range(3):
                if rng.random() < 0.5:
                    image = np.flip(image, axis=axis).copy()
                    mask = np.flip(mask, axis=axis).copy()
            if rng.random() < 0.35:
                scale = rng.uniform(0.9, 1.1)
                shift = rng.uniform(-0.08, 0.08)
                image = np.clip(image * scale + shift, -1.0, 1.0)
            if rng.random() < 0.25:
                noise = np.random.default_rng(rng.randrange(2**32)).normal(0.0, rng.uniform(0.0, 0.025), image.shape)
                image = np.clip(image + noise, -1.0, 1.0)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(image[None])).float(),
            "mask": torch.from_numpy(np.ascontiguousarray(mask[None])).float(),
            "subject_id": row["subject_id"],
            "sample_id": row["sample_id"],
            "source_type": row["source_type"],
            "volume_group": row.get("volume_group", "unknown"),
            "generator_provenance": row.get("generator_provenance", "unknown"),
            "spacing": torch.tensor(image_volume.spacing, dtype=torch.float32),
        }


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = min(8, out_channels)
        while out_channels % groups:
            groups -= 1
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.block(value)


class UNet3D(nn.Module):
    def __init__(self, base_channels: int = 8):
        super().__init__()
        b = base_channels
        self.enc1 = ConvBlock(1, b)
        self.enc2 = ConvBlock(b, b * 2)
        self.enc3 = ConvBlock(b * 2, b * 4)
        self.bridge = ConvBlock(b * 4, b * 8)
        self.pool = nn.MaxPool3d(2)
        self.up3 = nn.ConvTranspose3d(b * 8, b * 4, 2, stride=2)
        self.dec3 = ConvBlock(b * 8, b * 4)
        self.up2 = nn.ConvTranspose3d(b * 4, b * 2, 2, stride=2)
        self.dec2 = ConvBlock(b * 4, b * 2)
        self.up1 = nn.ConvTranspose3d(b * 2, b, 2, stride=2)
        self.dec1 = ConvBlock(b * 2, b)
        self.output = nn.Conv3d(b, 1, 1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(value)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        bridge = self.bridge(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(bridge), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        return self.output(self.dec1(torch.cat([self.up1(d2), e1], dim=1)))


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    dims = tuple(range(1, target.ndim))
    intersection = (probability * target).sum(dims)
    dice = (2.0 * intersection + 1.0) / (probability.sum(dims) + target.sum(dims) + 1.0)
    dice_loss = 1.0 - dice.mean()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = probability * target + (1.0 - probability) * (1.0 - target)
    alpha = 0.75 * target + 0.25 * (1.0 - target)
    focal = (alpha * (1.0 - pt).pow(2.0) * bce).mean()
    return dice_loss + focal


def binary_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    pred = prediction.astype(bool)
    truth = target.astype(bool)
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    if tp + fp:
        precision = tp / (tp + fp)
    else:
        precision = 1.0 if not truth.any() else 0.0
    return {
        "dice": (2.0 * tp) / (2.0 * tp + fp + fn) if tp + fp + fn else 1.0,
        "recall": tp / (tp + fn) if tp + fn else 1.0,
        "precision": precision,
    }


def hd95(prediction: np.ndarray, target: np.ndarray, spacing: tuple[float, float, float]) -> float:
    pred = prediction.astype(bool)
    truth = target.astype(bool)
    if not pred.any() and not truth.any():
        return 0.0
    if not pred.any() or not truth.any():
        return float(math.sqrt(sum(((size - 1) * gap) ** 2 for size, gap in zip(pred.shape, spacing))))
    structure = ndimage.generate_binary_structure(3, 1)
    pred_surface = pred ^ ndimage.binary_erosion(pred, structure=structure, border_value=0)
    truth_surface = truth ^ ndimage.binary_erosion(truth, structure=structure, border_value=0)
    distance_to_pred = ndimage.distance_transform_edt(~pred_surface, sampling=spacing)
    distance_to_truth = ndimage.distance_transform_edt(~truth_surface, sampling=spacing)
    distances = np.concatenate([distance_to_pred[truth_surface], distance_to_truth[pred_surface]])
    return float(np.percentile(distances, 95)) if distances.size else 0.0


def component_recall(
    prediction: np.ndarray,
    target: np.ndarray,
    spacing: tuple[float, float, float],
    maximum_volume_mm3: float,
    minimum_overlap_fraction: float,
) -> tuple[float, int, int]:
    labels, count = ndimage.label(target.astype(bool), structure=np.ones((3, 3, 3), dtype=np.uint8))
    eligible = 0
    detected = 0
    for label_index in range(1, count + 1):
        component = labels == label_index
        size = int(component.sum())
        volume_mm3 = size * math.prod(spacing)
        if maximum_volume_mm3 > 0 and volume_mm3 > maximum_volume_mm3:
            continue
        eligible += 1
        overlap_fraction = float(prediction[component].sum()) / max(size, 1)
        detected += int(overlap_fraction >= minimum_overlap_fraction)
    return (detected / eligible if eligible else math.nan), detected, eligible


def loader(rows: list[dict[str, str]], args: argparse.Namespace, training: bool) -> DataLoader:
    dataset = LesionDataset(rows, tuple(args.target_shape), training, args.online_augmentation, args.seed, args.cache_size)
    generator = torch.Generator().manual_seed(args.seed)
    sampler = None
    if training and args.steps_per_epoch > 0:
        sampler = RandomSampler(
            dataset,
            replacement=True,
            num_samples=args.steps_per_epoch * args.batch_size,
            generator=generator,
        )
    return DataLoader(
        dataset,
        batch_size=args.batch_size if training else 1,
        shuffle=training and sampler is None,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        generator=generator,
    )


def infer(model: nn.Module, data_loader: DataLoader, device: torch.device, amp_enabled: bool) -> list[dict[str, Any]]:
    model.eval()
    outputs = []
    with torch.no_grad():
        for batch in data_loader:
            image = batch["image"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                probability = torch.sigmoid(model(image))
            outputs.append(
                {
                    "probability": probability[0, 0].float().cpu().numpy(),
                    "target": batch["mask"][0, 0].numpy() > 0.5,
                    "subject_id": batch["subject_id"][0],
                    "sample_id": batch["sample_id"][0],
                    "source_type": batch["source_type"][0],
                    "volume_group": batch["volume_group"][0],
                    "generator_provenance": batch["generator_provenance"][0],
                    "spacing": tuple(float(value) for value in batch["spacing"][0].tolist()),
                }
            )
    return outputs


def threshold_score(outputs: list[dict[str, Any]], threshold: float) -> float:
    values = [binary_metrics(item["probability"] >= threshold, item["target"])["dice"] for item in outputs]
    return float(np.mean(values)) if values else math.nan


def soft_dice_score(outputs: list[dict[str, Any]]) -> float:
    values = []
    for item in outputs:
        probability = item["probability"].astype(np.float64)
        target = item["target"].astype(np.float64)
        values.append((2.0 * float((probability * target).sum()) + 1.0) / (float(probability.sum() + target.sum()) + 1.0))
    return float(np.mean(values)) if values else math.nan


def evaluate_outputs(
    outputs: list[dict[str, Any]],
    threshold: float,
    small_lesion_volume_mm3: float,
    component_overlap_fraction: float,
) -> list[dict[str, Any]]:
    rows = []
    for item in outputs:
        prediction = item["probability"] >= threshold
        metrics = binary_metrics(prediction, item["target"])
        small_recall, detected, eligible = component_recall(
            prediction,
            item["target"],
            item["spacing"],
            small_lesion_volume_mm3,
            component_overlap_fraction,
        )
        rows.append(
            {
                "subject_id": item["subject_id"],
                "sample_id": item["sample_id"],
                "source_type": item["source_type"],
                "volume_group": item["volume_group"],
                "generator_provenance": item["generator_provenance"],
                **metrics,
                "hd95": hd95(prediction, item["target"], item["spacing"]),
                "small_lesion_recall": small_recall,
                "small_components_detected": detected,
                "small_components_total": eligible,
                "gt_lesion_voxels": int(item["target"].sum()),
                "pred_lesion_voxels": int(prediction.sum()),
                "prediction_empty": int(not prediction.any()),
                "ground_truth_empty": int(not item["target"].any()),
                "large_lesion_dice": metrics["dice"] if item["volume_group"] == "large" else math.nan,
            }
        )
    return rows


def finite_mean(rows: list[dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows if key in row and math.isfinite(float(row[key]))]
    return float(np.mean(values)) if values else math.nan


def run(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        if hasattr(torch, "use_deterministic_algorithms"):
            torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    rows = read_csv(args.manifest)
    heldout_synthetic = [
        row.get("sample_id", "")
        for row in rows
        if row.get("split") in {"val", "test"} and str(row.get("is_synthetic", "0")) == "1"
    ]
    if heldout_synthetic:
        raise RuntimeError(f"Synthetic samples are forbidden in validation/test splits: {heldout_synthetic[:5]}")
    split_rows = {split: [row for row in rows if row.get("split") == split] for split in ("train", "val", "test")}
    if any(not split_rows[split] for split in split_rows):
        raise RuntimeError(f"Manifest must contain non-empty train/val/test splits: {args.manifest}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = UNet3D(args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.learning_rate * 0.05)
    amp_enabled = bool(args.amp and device.type == "cuda")
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    else:  # pragma: no cover - compatibility with older PyTorch training servers.
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    train_loader = loader(split_rows["train"], args, True)
    val_loader = loader(split_rows["val"], args, False)
    history = []
    best_dice = -math.inf
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            image = batch["image"].to(device, non_blocking=True)
            target = batch["mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                loss = segmentation_loss(model(image), target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()
        val_outputs = infer(model, val_loader, device, amp_enabled)
        val_soft_dice = soft_dice_score(val_outputs)
        val_dice = threshold_score(val_outputs, 0.5)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_soft_dice": val_soft_dice, "val_dice_0_5": val_dice, "learning_rate": optimizer.param_groups[0]["lr"]})
        print(f"[epoch {epoch:03d}] loss={history[-1]['train_loss']:.6f} val_soft_dice={val_soft_dice:.6f} val_dice_0.5={val_dice:.6f}", flush=True)
        if val_soft_dice > best_dice + args.min_delta:
            best_dice = val_soft_dice
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_config": {"base_channels": args.base_channels},
                    "epoch": epoch,
                    "val_soft_dice": val_soft_dice,
                    "val_dice_0_5": val_dice,
                    "manifest": str(args.manifest),
                    "seed": args.seed,
                },
                args.output_dir / "best.pt",
            )
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= args.patience:
            print(f"[early-stop] no validation improvement for {args.patience} epochs", flush=True)
            break

    try:
        checkpoint = torch.load(args.output_dir / "best.pt", map_location=device, weights_only=False)
    except TypeError:  # pragma: no cover - compatibility with older PyTorch.
        checkpoint = torch.load(args.output_dir / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    val_outputs = infer(model, val_loader, device, amp_enabled)
    thresholds = [round(value, 2) for value in np.arange(0.10, 0.91, 0.05)]
    threshold_scores = {str(value): threshold_score(val_outputs, value) for value in thresholds}
    best_threshold = max(thresholds, key=lambda value: threshold_scores[str(value)])
    test_outputs = infer(model, loader(split_rows["test"], args, False), device, amp_enabled)
    metric_rows = evaluate_outputs(
        test_outputs,
        best_threshold,
        args.small_lesion_volume_mm3,
        args.component_overlap_fraction,
    )
    for row in metric_rows:
        row["group"] = args.group
        row["seed"] = args.seed
        row["best_epoch"] = best_epoch
        row["threshold"] = best_threshold

    summary = {
        "group": args.group,
        "seed": args.seed,
        "manifest": str(args.manifest.resolve()),
        "train_count": len(split_rows["train"]),
        "val_count": len(split_rows["val"]),
        "test_count": len(split_rows["test"]),
        "best_epoch": best_epoch,
        "best_val_soft_dice": best_dice,
        "selected_threshold": best_threshold,
        "threshold_scores": threshold_scores,
        "metrics": {key: finite_mean(metric_rows, key) for key in ("dice", "recall", "precision", "hd95", "small_lesion_recall", "large_lesion_dice")},
    }
    write_json(args.output_dir / "run_config.json", vars(args))
    write_json(args.output_dir / "training_history.json", history)
    write_csv(args.output_dir / "segmentation_metrics.csv", metric_rows)
    write_json(args.output_dir / "evaluation_summary.json", summary)
    report = [
        f"# Step18 Segmentation: {args.group}",
        "",
        f"- Seed: {args.seed}",
        f"- Best epoch: {best_epoch}",
        f"- Selected threshold: {best_threshold:.2f}",
        f"- Test cases: {len(metric_rows)}",
        "",
        "| Metric | Mean |",
        "|---|---:|",
    ]
    report.extend(f"| {key} | {value:.6f} |" for key, value in summary["metrics"].items())
    (args.output_dir / "evaluation_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"[done] Step18 run: {args.output_dir}", flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Train a compact 3D lesion segmentation model for Step18.")
    result.add_argument("--manifest", type=Path, required=True)
    result.add_argument("--group", type=str, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--epochs", type=int, default=200)
    result.add_argument("--patience", type=int, default=30)
    result.add_argument("--min-delta", type=float, default=1e-4)
    result.add_argument("--batch-size", type=int, default=1)
    result.add_argument("--steps-per-epoch", type=int, default=64, help="Fixed optimizer steps per epoch for equal compute across groups; 0 uses one full manifest pass.")
    result.add_argument("--base-channels", type=int, default=8)
    result.add_argument("--learning-rate", type=float, default=2e-4)
    result.add_argument("--weight-decay", type=float, default=1e-4)
    result.add_argument("--grad-clip", type=float, default=1.0)
    result.add_argument("--target-shape", type=int, nargs=3, default=(128, 128, 128))
    result.add_argument("--small-lesion-volume-mm3", type=float, default=1000.0)
    result.add_argument("--component-overlap-fraction", type=float, default=0.10)
    result.add_argument("--cache-size", type=int, default=8)
    result.add_argument("--num-workers", type=int, default=0)
    result.add_argument("--seed", type=int, default=20260718)
    result.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    result.add_argument("--amp", action="store_true", default=True)
    result.add_argument("--no-amp", dest="amp", action="store_false")
    result.add_argument("--online-augmentation", action="store_true", default=False, help="Optional common online augmentation; disabled for the primary real-only comparison.")
    result.add_argument("--deterministic", action="store_true", default=True)
    result.add_argument("--non-deterministic", dest="deterministic", action="store_false")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
