#!/usr/bin/env python3
"""Shared contracts for the Step19 external-anatomy transfer ablation."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import random
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


REPO_ROOT = Path(__file__).resolve().parents[4]
STEP_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_BONBID_COUNTS = {"train": 56, "val": 10, "test": 16}
TARGET_SHAPE = (128, 128, 128)
DOMAINS = ("dhcp", "feta", "bonbid")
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


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(key for row in rows for key in row.keys()))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value).replace("\\", "/")
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        return value.item() if value.numel() == 1 else value.tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().upper()


def set_determinism(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)


def open_binary(path: Path) -> bytes:
    return gzip.open(path, "rb").read() if path.suffix.lower() == ".gz" else path.read_bytes()


def read_nifti(path: Path) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Read a 3-D NIfTI without requiring nibabel on the training server."""
    raw = open_binary(path)
    if len(raw) < 352:
        raise ValueError("NIfTI is too small: %s" % path)
    little = struct.unpack("<i", raw[:4])[0]
    big = struct.unpack(">i", raw[:4])[0]
    endian = "<" if little == 348 else ">" if big == 348 else None
    if endian is None:
        raise ValueError("Invalid NIfTI header: %s" % path)
    dim = struct.unpack(endian + "8h", raw[40:56])
    shape = tuple(int(value) for value in dim[1:4])
    datatype = struct.unpack(endian + "h", raw[70:72])[0]
    bitpix = struct.unpack(endian + "h", raw[72:74])[0]
    pixdim = struct.unpack(endian + "8f", raw[76:108])
    offset = int(round(struct.unpack(endian + "f", raw[108:112])[0]))
    slope = struct.unpack(endian + "f", raw[112:116])[0]
    intercept = struct.unpack(endian + "f", raw[116:120])[0]
    if datatype not in NIFTI_DTYPES:
        raise ValueError("Unsupported NIfTI datatype %s: %s" % (datatype, path))
    dtype = np.dtype(NIFTI_DTYPES[datatype]).newbyteorder(endian)
    count = int(math.prod(shape))
    payload = raw[offset : offset + count * (bitpix // 8)]
    if len(payload) != count * (bitpix // 8):
        raise ValueError("Truncated NIfTI payload: %s" % path)
    array = np.frombuffer(payload, dtype=dtype, count=count).reshape(shape, order="F").astype(np.float32)
    if slope not in (0.0, 1.0) and np.isfinite(slope):
        array = array * slope + intercept
    elif intercept != 0.0 and np.isfinite(intercept):
        array = array + intercept
    spacing = tuple(float(abs(value)) if abs(value) > 0 else 1.0 for value in pixdim[1:4])
    return array, spacing


def center_crop_or_pad(array: np.ndarray, target_shape: Tuple[int, int, int]) -> np.ndarray:
    result = np.zeros(target_shape, dtype=array.dtype)
    source_slices = []
    target_slices = []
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


def normalize_mri(
    image: np.ndarray,
    support: np.ndarray,
    percentile_low: float,
    percentile_high: float,
) -> np.ndarray:
    """Robustly normalize brain voxels to [-1, 1] and set background to -1."""
    image = np.asarray(image, dtype=np.float32)
    support_bool = np.asarray(support) > 0
    valid = image[np.isfinite(image) & support_bool]
    if valid.size < 100:
        valid = image[np.isfinite(image)]
    if valid.size == 0:
        raise ValueError("Image has no finite voxels")
    low, high = np.percentile(valid, [percentile_low, percentile_high])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        raise ValueError("Degenerate intensity range")
    normalized = (np.clip(np.nan_to_num(image, nan=float(low)), low, high) - low) / (high - low)
    normalized = normalized.astype(np.float32) * 2.0 - 1.0
    normalized[~support_bool] = -1.0
    return normalized


@dataclass
class Case:
    dataset: str
    domain: str
    subject_id: str
    entity_id: str
    split: str
    image_path: Path
    mask_path: Path
    mask_semantics: str
    test_locked: bool


def load_manifest_cases(
    manifest: Path,
    domains: Iterable[str],
    splits: Iterable[str],
    purpose: str,
) -> List[Case]:
    allowed_domains = set(domains)
    allowed_splits = set(splits)
    if "test" in allowed_splits:
        raise RuntimeError("Step19 training/evaluation code refuses BONBID test access before promotion")
    cases = []
    for row in read_csv(manifest):
        domain = row["domain"].strip().lower()
        split = row["split"].strip().lower()
        if domain not in allowed_domains or split not in allowed_splits:
            continue
        use_field = "use_for_%s" % purpose
        if row.get(use_field, "0") != "1":
            continue
        test_locked = row.get("test_locked", "0") == "1"
        if test_locked:
            raise RuntimeError("A test-locked row entered %s: %s" % (purpose, row.get("subject_id")))
        image_path = REPO_ROOT / Path(row["image_path"])
        mask_path = REPO_ROOT / Path(row["mask_path"])
        if not image_path.exists() or not mask_path.exists():
            raise FileNotFoundError("Missing manifest file: %s or %s" % (image_path, mask_path))
        cases.append(
            Case(
                dataset=row["dataset"],
                domain=domain,
                subject_id=row["subject_id"],
                entity_id=row["entity_id"],
                split=split,
                image_path=image_path,
                mask_path=mask_path,
                mask_semantics=row["mask_semantics"],
                test_locked=test_locked,
            )
        )
    if not cases:
        raise RuntimeError("No cases selected for domains=%s splits=%s purpose=%s" % (allowed_domains, allowed_splits, purpose))
    return sorted(cases, key=lambda item: (item.domain, item.entity_id, item.subject_id))


class AnatomyDataset(Dataset):
    def __init__(
        self,
        cases: Sequence[Case],
        target_shape: Tuple[int, int, int] = TARGET_SHAPE,
        percentile_low: float = 1.0,
        percentile_high: float = 99.0,
        augment: bool = False,
    ):
        self.cases = list(cases)
        self.target_shape = target_shape
        self.percentile_low = percentile_low
        self.percentile_high = percentile_high
        self.augment = augment

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        case = self.cases[index]
        image, _ = read_nifti(case.image_path)
        mask, _ = read_nifti(case.mask_path)
        if image.shape != mask.shape:
            raise RuntimeError("Image/mask shape mismatch for %s" % case.subject_id)
        if case.mask_semantics == "tissue_labels":
            support = (mask > 0).astype(np.float32)
            lesion = np.zeros_like(support)
        elif case.mask_semantics == "lesion_binary":
            lesion = (mask > 0).astype(np.float32)
            finite = np.isfinite(image)
            nonzero = finite & (np.abs(image) > 1e-8)
            support = nonzero.astype(np.float32)
            if support.mean() < 0.02:
                support = finite.astype(np.float32)
        else:
            raise RuntimeError("Unknown mask semantics: %s" % case.mask_semantics)
        image = center_crop_or_pad(image, self.target_shape)
        support = center_crop_or_pad(support, self.target_shape)
        lesion = center_crop_or_pad(lesion, self.target_shape)
        image = normalize_mri(image, support, self.percentile_low, self.percentile_high)
        if self.augment:
            for axis in range(3):
                if random.random() < 0.5:
                    image = np.flip(image, axis=axis).copy()
                    support = np.flip(support, axis=axis).copy()
                    lesion = np.flip(lesion, axis=axis).copy()
        return {
            "image": torch.from_numpy(image[None].astype(np.float32)),
            "support": torch.from_numpy(support[None].astype(np.float32)),
            "lesion": torch.from_numpy(lesion[None].astype(np.float32)),
            "domain": case.domain,
            "subject_id": case.subject_id,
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


class AnatomyTransferAutoencoder(nn.Module):
    """Domain-specific appearance paths with a shared anatomical bottleneck."""

    def __init__(self, base_channels: int = 24, latent_channels: int = 2):
        super().__init__()
        self.base_channels = base_channels
        self.latent_channels = latent_channels
        self.stems = nn.ModuleDict({domain: ConvBlock(1, base_channels) for domain in DOMAINS})
        self.shared_encoder = ConvBlock(base_channels, base_channels * 2, stride=2)
        self.conv_mu = nn.Conv3d(base_channels * 2, latent_channels, 1)
        self.conv_logvar = nn.Conv3d(base_channels * 2, latent_channels, 1)
        self.conv_decode = nn.Conv3d(latent_channels, base_channels * 2, 1)
        self.shared_decoder = ConvBlock(base_channels * 2, base_channels * 2)
        self.shared_upsample = ConvBlock(base_channels * 2, base_channels)
        self.image_heads = nn.ModuleDict(
            {domain: nn.Sequential(nn.Conv3d(base_channels, 1, 3, padding=1), nn.Tanh()) for domain in DOMAINS}
        )
        self.support_head = nn.Conv3d(base_channels, 1, 1)

    def encode(self, image: torch.Tensor, domain: str) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.shared_encoder(self.stems[domain](image))
        return self.conv_mu(features), self.conv_logvar(features)

    def decode_features(self, latent: torch.Tensor) -> torch.Tensor:
        value = self.shared_decoder(self.conv_decode(latent))
        value = F.interpolate(value, scale_factor=2.0, mode="trilinear", align_corners=False)
        return self.shared_upsample(value)

    def forward_domain(self, image: torch.Tensor, domain: str) -> Dict[str, torch.Tensor]:
        mu, logvar = self.encode(image, domain)
        features = self.decode_features(mu)
        return {
            "reconstruction": self.image_heads[domain](features),
            "support_logits": self.support_head(features),
            "mu": mu,
            "logvar": logvar,
        }

    def forward_mixed(self, image: torch.Tensor, domains: Sequence[str]) -> Dict[str, torch.Tensor]:
        reconstruction: Optional[torch.Tensor] = None
        support_logits: Optional[torch.Tensor] = None
        mu: Optional[torch.Tensor] = None
        logvar: Optional[torch.Tensor] = None
        for domain in sorted(set(domains)):
            indices = [index for index, value in enumerate(domains) if value == domain]
            if domain not in self.stems:
                raise RuntimeError("Unknown domain in batch: %s" % domain)
            index_tensor = torch.tensor(indices, device=image.device, dtype=torch.long)
            outputs = self.forward_domain(image.index_select(0, index_tensor), domain)
            if reconstruction is None:
                reconstruction = outputs["reconstruction"].new_empty(image.shape)
                support_logits = outputs["support_logits"].new_empty(image.shape)
                latent_shape = (image.shape[0],) + tuple(outputs["mu"].shape[1:])
                mu = outputs["mu"].new_empty(latent_shape)
                logvar = outputs["logvar"].new_empty(latent_shape)
            reconstruction.index_copy_(0, index_tensor, outputs["reconstruction"])
            support_logits.index_copy_(0, index_tensor, outputs["support_logits"])
            mu.index_copy_(0, index_tensor, outputs["mu"])
            logvar.index_copy_(0, index_tensor, outputs["logvar"])
        if reconstruction is None or support_logits is None or mu is None or logvar is None:
            raise RuntimeError("forward_mixed requires at least one domain")
        return {"reconstruction": reconstruction, "support_logits": support_logits, "mu": mu, "logvar": logvar}


def initialize_bonbid_from_external(model: AnatomyTransferAutoencoder) -> None:
    """Average only appearance-specific T2 paths; shared anatomy weights stay exact."""
    with torch.no_grad():
        bonbid_stem = model.stems["bonbid"].state_dict()
        dhcp_stem = model.stems["dhcp"].state_dict()
        feta_stem = model.stems["feta"].state_dict()
        for key in bonbid_stem:
            bonbid_stem[key].copy_((dhcp_stem[key] + feta_stem[key]) * 0.5)
        bonbid_head = model.image_heads["bonbid"].state_dict()
        dhcp_head = model.image_heads["dhcp"].state_dict()
        feta_head = model.image_heads["feta"].state_dict()
        for key in bonbid_head:
            bonbid_head[key].copy_((dhcp_head[key] + feta_head[key]) * 0.5)


def gradient_l1(reconstruction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.stack([F.l1_loss(reconstruction.diff(dim=axis), target.diff(dim=axis)) for axis in (2, 3, 4)]).mean()


def high_frequency_l1(reconstruction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    recon_blur = F.avg_pool3d(reconstruction, 3, 1, 1)
    target_blur = F.avg_pool3d(target, 3, 1, 1)
    return F.l1_loss(reconstruction - recon_blur, target - target_blur)


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    numerator = 2.0 * (probability * target).sum((1, 2, 3, 4)) + 1.0
    denominator = probability.sum((1, 2, 3, 4)) + target.sum((1, 2, 3, 4)) + 1.0
    return 1.0 - (numerator / denominator).mean()


def lesion_boundary_l1(reconstruction: torch.Tensor, target: torch.Tensor, lesion: torch.Tensor) -> torch.Tensor:
    if float(lesion.sum().detach()) <= 0:
        return reconstruction.new_tensor(0.0)
    lesion = (lesion > 0.5).to(reconstruction.dtype)
    dilated = F.max_pool3d(lesion, 3, 1, 1)
    eroded = 1.0 - F.max_pool3d(1.0 - lesion, 3, 1, 1)
    boundary = torch.clamp(dilated - eroded, 0.0, 1.0)
    return (torch.abs(reconstruction - target) * boundary).sum() / boundary.sum().clamp_min(1.0)


def lesion_contrast_l1(reconstruction: torch.Tensor, target: torch.Tensor, lesion: torch.Tensor) -> torch.Tensor:
    if float(lesion.sum().detach()) <= 0:
        return reconstruction.new_tensor(0.0)
    lesion = (lesion > 0.5).to(reconstruction.dtype)
    shell = (F.max_pool3d(lesion, 7, 1, 3) - lesion).clamp(0.0, 1.0)
    lesion_count = lesion.sum((1, 2, 3, 4)).clamp_min(1.0)
    shell_count = shell.sum((1, 2, 3, 4)).clamp_min(1.0)
    target_delta = (target * lesion).sum((1, 2, 3, 4)) / lesion_count - (target * shell).sum((1, 2, 3, 4)) / shell_count
    recon_delta = (reconstruction * lesion).sum((1, 2, 3, 4)) / lesion_count - (reconstruction * shell).sum((1, 2, 3, 4)) / shell_count
    return F.l1_loss(recon_delta, target_delta)


def compute_losses(outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], args: Any) -> Tuple[torch.Tensor, Dict[str, float]]:
    reconstruction = outputs["reconstruction"]
    image = batch["image"]
    support = batch["support"]
    lesion = batch["lesion"]
    weight = 1.0 + args.foreground_loss_weight * support + args.lesion_loss_weight * lesion
    reconstruction_l1 = (torch.abs(reconstruction - image) * weight).mean() / weight.mean()
    global_l1 = F.l1_loss(reconstruction, image)
    anatomy_bce = F.binary_cross_entropy_with_logits(outputs["support_logits"], support)
    anatomy_dice = soft_dice_loss(outputs["support_logits"], support)
    grad = gradient_l1(reconstruction, image)
    highfreq = high_frequency_l1(reconstruction, image)
    boundary = lesion_boundary_l1(reconstruction, image, lesion)
    contrast = lesion_contrast_l1(reconstruction, image, lesion)
    lesion_l1 = (torch.abs(reconstruction - image) * lesion).sum() / lesion.sum().clamp_min(1.0)
    kl = -0.5 * torch.mean(1.0 + outputs["logvar"] - outputs["mu"].pow(2) - outputs["logvar"].exp())
    total = (
        reconstruction_l1
        + args.gradient_loss_weight * grad
        + args.high_frequency_loss_weight * highfreq
        + args.anatomy_bce_weight * anatomy_bce
        + args.anatomy_dice_weight * anatomy_dice
        + args.lesion_boundary_loss_weight * boundary
        + args.lesion_contrast_loss_weight * contrast
        + args.kl_weight * kl
    )
    metrics = {
        "loss": float(total.detach()),
        "global_l1": float(global_l1.detach()),
        "weighted_reconstruction_l1": float(reconstruction_l1.detach()),
        "gradient_l1": float(grad.detach()),
        "high_frequency_l1": float(highfreq.detach()),
        "anatomy_bce": float(anatomy_bce.detach()),
        "anatomy_dice_loss": float(anatomy_dice.detach()),
        "lesion_l1": float(lesion_l1.detach()),
        "lesion_boundary_l1": float(boundary.detach()),
        "lesion_contrast_l1": float(contrast.detach()),
        "kl": float(kl.detach()),
    }
    return total, metrics


def mean_metrics(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0].keys()}


def checkpoint_load(path: Path, map_location: str = "cpu") -> Dict[str, Any]:
    import pathlib

    original_posix_path = pathlib.PosixPath
    original_windows_path = pathlib.WindowsPath
    try:
        if os.name == "nt":
            pathlib.PosixPath = pathlib.WindowsPath
        else:
            pathlib.WindowsPath = pathlib.PosixPath
        try:
            return torch.load(path, map_location=map_location, weights_only=False)
        except TypeError:
            return torch.load(path, map_location=map_location)
    finally:
        pathlib.PosixPath = original_posix_path
        pathlib.WindowsPath = original_windows_path
