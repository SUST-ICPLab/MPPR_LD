#!/usr/bin/env python3
"""Freeze the promoted Step19 checkpoint and convert it to the Step14D decoder contract."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch


REPO_ROOT = Path(__file__).resolve().parents[4]
STEP19 = REPO_ROOT / "code/ultra/19_external_anatomy_pretraining"
STEP14_IMPL = REPO_ROOT / "code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py"
EXPECTED_SOURCE_SHA256 = "9A61862DB0BD1ACAEDFC3DBC2E7F4CC3C31D64E088A9683DDB1E3E562B8005B7"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def torch_load(path: Path, device: str | torch.device = "cpu") -> Any:
    import pathlib

    posix, windows = pathlib.PosixPath, pathlib.WindowsPath
    try:
        if os.name == "nt":
            pathlib.PosixPath = pathlib.WindowsPath
        else:
            pathlib.WindowsPath = pathlib.PosixPath
        try:
            return torch.load(path, map_location=device, weights_only=False)
        except TypeError:
            return torch.load(path, map_location=device)
    finally:
        pathlib.PosixPath, pathlib.WindowsPath = posix, windows


def mapped_state(source: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    rules = (
        ("stems.bonbid.", "encoder.0."),
        ("shared_encoder.", "encoder.1."),
        ("conv_mu.", "conv_mu."),
        ("conv_logvar.", "conv_logvar."),
        ("conv_decode.", "conv_decode."),
        ("shared_decoder.", "decoder.0."),
        ("shared_upsample.", "decoder.1.block."),
        ("image_heads.bonbid.0.", "decoder.2."),
    )
    target: dict[str, torch.Tensor] = {}
    for key, value in source.items():
        for old, new in rules:
            if key.startswith(old):
                target[new + key[len(old):]] = value.detach().cpu()
                break
    return target


def main(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise RuntimeError(f"Integration output is non-empty: {args.output_dir}. Use --overwrite only for an intentional rebuild.")
    promotion = load_json(args.promotion)
    if promotion.get("status") != "PROMOTED" or promotion.get("test_used") is not False:
        raise RuntimeError("Step19 Phase A must be PROMOTED with test_used=false.")
    if promotion.get("fine_tune_seeds") != [20260728, 20260729]:
        raise RuntimeError("Unexpected Step19 promotion seeds.")
    for item in promotion.get("evidence", []):
        for field, hash_field in (("numeric_audit", "numeric_audit_sha256"), ("visual_gate", "visual_gate_sha256")):
            path = REPO_ROOT / item[field]
            if sha256_file(path) != item[hash_field]:
                raise RuntimeError(f"Promotion evidence hash mismatch: {path}")
    audits = []
    for seed in promotion["fine_tune_seeds"]:
        path = STEP19 / f"evaluation/step19_transfer_ablation_seed{seed}_val/numeric_audit.json"
        payload = load_json(path)
        audits.append((float(payload["metrics"]["lesion_l1"]["transfer_mean"]), seed, payload))
    audits.sort()
    selected_metric, selected_seed, selected_audit = audits[0]
    if selected_seed != 20260729:
        raise RuntimeError("Preregistered minimum transfer validation lesion-L1 rule no longer selects seed20260729.")
    if sha256_file(args.source_checkpoint) != EXPECTED_SOURCE_SHA256:
        raise RuntimeError("Selected source checkpoint SHA256 mismatch.")
    if selected_audit["transfer_checkpoint_sha256"] != EXPECTED_SOURCE_SHA256:
        raise RuntimeError("Selected numeric audit is not bound to the source checkpoint.")

    step19_common = load_module("step19b_source_common", STEP19 / "scripts/common.py")
    step14 = load_module("step19b_highres_impl", STEP14_IMPL)
    source_payload = torch_load(args.source_checkpoint)
    config = source_payload.get("model_config") or {}
    if config.get("input_shape") != [128, 128, 128] or int(config.get("base_channels", -1)) != 24 or int(config.get("latent_channels", -1)) != 2:
        raise RuntimeError(f"Unexpected selected checkpoint model_config: {config}")
    source_model = step19_common.AnatomyTransferAutoencoder(24, 2).eval()
    source_model.load_state_dict(source_payload["model_state"], strict=True)
    target_model = step14.HighResAutoencoder((128, 128, 128), 24, 2, 2).eval()
    target_model.load_state_dict(mapped_state(source_payload["model_state"]), strict=True)

    generator = torch.Generator(device="cpu").manual_seed(20260729)
    probe = torch.randn((1, 1, args.probe_size, args.probe_size, args.probe_size), generator=generator)
    with torch.inference_mode():
        source_mu, source_logvar = source_model.encode(probe, "bonbid")
        source_recon = source_model.image_heads["bonbid"](source_model.decode_features(source_mu))
        target_recon, target_mu, target_logvar = target_model.reconstruct(probe)
    errors = {
        "mu_max_abs": float((source_mu - target_mu).abs().max()),
        "logvar_max_abs": float((source_logvar - target_logvar).abs().max()),
        "reconstruction_max_abs": float((source_recon - target_recon).abs().max()),
    }
    if max(errors.values()) > args.tolerance:
        raise RuntimeError(f"Conversion equivalence failed: {errors}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "step19b_bonbid_autoencoder.pt"
    torch.save({
        "schema_version": "step19b_autoencoder_v1",
        "epoch": int(source_payload["epoch"]),
        "model_state": target_model.state_dict(),
        "model_config": {
            "input_shape": [128, 128, 128], "base_channels": 24,
            "latent_channels": 2, "spatial_downsample": 2,
            "latent_shape": [2, 64, 64, 64],
            "parameter_count": sum(p.numel() for p in target_model.parameters()),
        },
        "config": source_payload.get("training_config", {}),
        "provenance": {
            "selection_rule": "minimum transfer validation lesion_l1 among the two promoted Phase-A seeds",
            "selected_seed": selected_seed,
            "selected_validation_lesion_l1": selected_metric,
            "source_checkpoint": str(args.source_checkpoint).replace("\\", "/"),
            "source_checkpoint_sha256": EXPECTED_SOURCE_SHA256,
            "promotion": str(args.promotion).replace("\\", "/"),
            "promotion_sha256": sha256_file(args.promotion),
            "test_used": False,
        },
    }, checkpoint_path)
    contract = {
        "schema_version": "step19b_integration_v1",
        "status": "CONVERSION_PASS_REQUIRES_LATENT_EXPORT",
        "selection_rule": "minimum transfer validation lesion_l1 among promoted seeds",
        "selected_seed": selected_seed,
        "selected_validation_lesion_l1": selected_metric,
        "source_checkpoint_sha256": EXPECTED_SOURCE_SHA256,
        "autoencoder_checkpoint": str(checkpoint_path).replace("\\", "/"),
        "autoencoder_sha256": sha256_file(checkpoint_path),
        "autoencoder_implementation": str(STEP14_IMPL).replace("\\", "/"),
        "autoencoder_implementation_sha256": sha256_file(STEP14_IMPL),
        "equivalence": errors,
        "equivalence_tolerance": args.tolerance,
        "latent_sha256": None,
        "test_used": False,
        "next_required_step": "export_train_val_latents",
    }
    (args.output_dir / "STEP19B_INTEGRATION_CONTRACT.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    print(f"[PASS] converted checkpoint: {checkpoint_path}")
    print(json.dumps(errors, indent=2))


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--promotion", type=Path, default=STEP19 / "evaluation/STEP19_PHASE_A_TWO_SEED_PROMOTION.json")
    p.add_argument("--source-checkpoint", type=Path, default=STEP19 / "outputs/step19_bonbid_transfer_seed20260729/best.pt")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "code/ultra/19b_external_anatomy_generation/integration")
    p.add_argument("--probe-size", type=int, default=16)
    p.add_argument("--tolerance", type=float, default=1e-7)
    p.add_argument("--overwrite", action="store_true")
    return p


if __name__ == "__main__":
    main(parser().parse_args())
