#!/usr/bin/env python3
"""Train external-anatomy pretraining or the controlled BONBID transfer arms."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from common import (
    AnatomyDataset,
    AnatomyTransferAutoencoder,
    EXPECTED_BONBID_COUNTS,
    REPO_ROOT,
    checkpoint_load,
    compute_losses,
    initialize_bonbid_from_external,
    load_manifest_cases,
    mean_metrics,
    read_csv,
    set_determinism,
    sha256_file,
    write_json,
)


def validate_audit_contract(contract_path: Path, manifest_path: Path) -> Dict[str, Any]:
    import json

    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if contract.get("status") != "PASS" or contract.get("errors") != []:
        raise RuntimeError("Dataset contract is not PASS: %s" % contract_path)
    observed_hash = sha256_file(manifest_path)
    if contract.get("manifest_sha256") != observed_hash:
        raise RuntimeError("Canonical manifest hash differs from the audited contract")
    if contract.get("bonbid_frozen_split") != EXPECTED_BONBID_COUNTS:
        raise RuntimeError("Audit contract does not contain the frozen BONBID 56/10/16 split")
    if contract.get("bonbid_test_use_for_pretraining") != 0 or contract.get("bonbid_test_use_for_finetune") != 0:
        raise RuntimeError("Audit contract permits BONBID test use")
    return contract


def make_loader(dataset: AnatomyDataset, args: argparse.Namespace, training: bool, balance_domains: bool) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(args.seed + (0 if training else 10000))
    sampler = None
    shuffle = training
    if training and balance_domains:
        counts = Counter(case.domain for case in dataset.cases)
        weights = [1.0 / counts[case.domain] for case in dataset.cases]
        sampler = WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True, generator=generator)
        shuffle = False
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        generator=generator,
        drop_last=False,
    )


def diagnostic_subset(cases: Sequence[Any], maximum: Optional[int]) -> List[Any]:
    if maximum is None or maximum >= len(cases):
        return list(cases)
    by_domain: Dict[str, List[Any]] = {}
    for case in cases:
        by_domain.setdefault(case.domain, []).append(case)
    selected: List[Any] = []
    offset = 0
    domains = sorted(by_domain)
    while len(selected) < maximum:
        made_progress = False
        for domain in domains:
            if offset < len(by_domain[domain]) and len(selected) < maximum:
                selected.append(by_domain[domain][offset])
                made_progress = True
        if not made_progress:
            break
        offset += 1
    return selected


def run_epoch(
    model: AnatomyTransferAutoencoder,
    loader: DataLoader,
    optimizer: Optional[torch.optim.Optimizer],
    scaler: Any,
    device: torch.device,
    args: argparse.Namespace,
) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)
    metrics_rows: List[Dict[str, float]] = []
    accumulation = args.gradient_accumulation_steps if training else 1
    if training:
        optimizer.zero_grad(set_to_none=True)
    for batch_index, batch in enumerate(loader):
        tensor_batch = {
            "image": batch["image"].to(device, non_blocking=True).float(),
            "support": batch["support"].to(device, non_blocking=True).float(),
            "lesion": batch["lesion"].to(device, non_blocking=True).float(),
        }
        domains = list(batch["domain"])
        with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
            outputs = model.forward_mixed(tensor_batch["image"], domains)
            loss, metrics = compute_losses(outputs, tensor_batch, args)
        if training:
            group_start = (batch_index // accumulation) * accumulation
            group_size = min(accumulation, len(loader) - group_start)
            scaler.scale(loss / group_size).backward()
            if (batch_index + 1) % accumulation == 0 or batch_index + 1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        metrics_rows.append(metrics)
    return mean_metrics(metrics_rows)


def save_checkpoint(
    path: Path,
    model: AnatomyTransferAutoencoder,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    metrics: Dict[str, float],
    args: argparse.Namespace,
    provenance: Dict[str, Any],
) -> None:
    torch.save(
        {
            "schema_version": "step19_external_anatomy_v1",
            "phase": args.phase,
            "initialization": args.initialization,
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "metrics": metrics,
            "model_config": {
                "base_channels": args.base_channels,
                "latent_channels": args.latent_channels,
                "input_shape": list(args.target_shape),
                "spatial_downsample": 2,
                "latent_shape": [args.latent_channels] + [value // 2 for value in args.target_shape],
                "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
            },
            "training_config": vars(args),
            "provenance": provenance,
        },
        path,
    )


def run(args: argparse.Namespace) -> None:
    if args.gradient_accumulation_steps < 1:
        raise ValueError("gradient-accumulation-steps must be >= 1")
    if tuple(args.target_shape) != (128, 128, 128):
        raise RuntimeError("Phase A is preregistered at 128^3; resolution changes require a separate branch")
    contract = validate_audit_contract(args.audit_contract, args.manifest)
    set_determinism(args.seed, args.deterministic)

    if args.phase == "external_pretrain":
        if args.initialization != "scratch":
            raise RuntimeError("external_pretrain must start from scratch")
        domains = ("dhcp", "feta")
        purpose = "pretraining"
        balance_domains = True
    else:
        domains = ("bonbid",)
        purpose = "finetune"
        balance_domains = False
        if args.initialization == "transfer" and args.pretrained_checkpoint is None:
            raise RuntimeError("transfer initialization requires --pretrained-checkpoint")

    train_cases = load_manifest_cases(args.manifest, domains, ("train",), purpose)
    val_cases = load_manifest_cases(args.manifest, domains, ("val",), purpose)
    if args.phase == "bonbid_finetune":
        all_bonbid = [row for row in read_csv(args.manifest) if row["domain"] == "bonbid"]
        observed = Counter(row["split"] for row in all_bonbid)
        if dict(observed) != EXPECTED_BONBID_COUNTS:
            raise RuntimeError("BONBID manifest changed: %s" % dict(observed))
        if len(train_cases) != 56 or len(val_cases) != 10:
            raise RuntimeError("Fine-tuning must contain exactly 56 train and 10 validation cases")
    if (args.max_train_cases is not None or args.max_val_cases is not None) and not args.diagnostic_subset:
        raise RuntimeError("Case limits require --diagnostic-subset and are forbidden for formal runs")
    if args.diagnostic_subset:
        train_cases = diagnostic_subset(train_cases, args.max_train_cases)
        val_cases = diagnostic_subset(val_cases, args.max_val_cases)
        if not train_cases or not val_cases:
            raise RuntimeError("Diagnostic subset is empty")

    output_dir = args.output_dir / args.run_name
    if output_dir.exists() and not args.resume and not args.overwrite:
        raise RuntimeError("Run exists: %s. Use --resume or choose a new run name." % output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = AnatomyTransferAutoencoder(args.base_channels, args.latent_channels)
    pretrained_hash = None
    if args.phase == "bonbid_finetune" and args.initialization == "transfer":
        checkpoint = checkpoint_load(args.pretrained_checkpoint)
        if checkpoint.get("phase") != "external_pretrain":
            raise RuntimeError("Pretrained checkpoint is not an external_pretrain checkpoint")
        model_config = checkpoint.get("model_config", {})
        if model_config.get("base_channels") != args.base_channels or model_config.get("latent_channels") != args.latent_channels:
            raise RuntimeError("Pretrained model architecture differs from fine-tune architecture")
        source_manifest_hash = checkpoint.get("provenance", {}).get("manifest_sha256")
        if source_manifest_hash != sha256_file(args.manifest):
            raise RuntimeError("Pretrained checkpoint used a different canonical manifest")
        model.load_state_dict(checkpoint["model_state"], strict=True)
        initialize_bonbid_from_external(model)
        pretrained_hash = sha256_file(args.pretrained_checkpoint)
    model = model.to(device)

    train_loader = make_loader(
        AnatomyDataset(train_cases, tuple(args.target_shape), args.percentile_low, args.percentile_high, augment=True),
        args,
        training=True,
        balance_domains=balance_domains,
    )
    val_loader = make_loader(
        AnatomyDataset(val_cases, tuple(args.target_shape), args.percentile_low, args.percentile_high, augment=False),
        args,
        training=False,
        balance_domains=False,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=args.lr_patience, min_lr=args.min_learning_rate)
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler(device.type, enabled=args.amp and device.type == "cuda")
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    provenance = {
        "manifest": str(args.manifest),
        "manifest_sha256": sha256_file(args.manifest),
        "audit_contract": str(args.audit_contract),
        "audit_contract_sha256": sha256_file(args.audit_contract),
        "audit_status": contract["status"],
        "pretrained_checkpoint": str(args.pretrained_checkpoint) if args.pretrained_checkpoint else None,
        "pretrained_checkpoint_sha256": pretrained_hash,
        "train_subjects": [case.subject_id for case in train_cases],
        "val_subjects": [case.subject_id for case in val_cases],
        "test_subjects_loaded": [],
        "test_used": False,
        "external_t2_used_as_adc_target": False,
    }
    run_config = {
        **vars(args),
        "target_shape": list(args.target_shape),
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
        "diagnostic_subset": args.diagnostic_subset,
        "train_count": len(train_cases),
        "val_count": len(val_cases),
        "train_domain_counts": dict(Counter(case.domain for case in train_cases)),
        "val_domain_counts": dict(Counter(case.domain for case in val_cases)),
        "provenance": provenance,
    }
    write_json(output_dir / "run_config.json", run_config)

    history: List[Dict[str, Any]] = []
    best_val = math.inf
    best_epoch = 0
    stale = 0
    start_epoch = 1
    last_path = output_dir / "last.pt"
    history_path = output_dir / "training_history.json"
    if args.resume and last_path.exists():
        resume_checkpoint = checkpoint_load(last_path, map_location=str(device))
        if resume_checkpoint.get("phase") != args.phase or resume_checkpoint.get("initialization") != args.initialization:
            raise RuntimeError("Resume checkpoint phase/initialization mismatch")
        if resume_checkpoint.get("provenance", {}).get("manifest_sha256") != provenance["manifest_sha256"]:
            raise RuntimeError("Resume checkpoint manifest mismatch")
        model.load_state_dict(resume_checkpoint["model_state"], strict=True)
        optimizer.load_state_dict(resume_checkpoint["optimizer_state"])
        scheduler.load_state_dict(resume_checkpoint["scheduler_state"])
        start_epoch = int(resume_checkpoint["epoch"]) + 1
        best_path = output_dir / "best.pt"
        if best_path.exists():
            best_checkpoint = checkpoint_load(best_path)
            best_val = float(best_checkpoint["metrics"]["loss"])
            best_epoch = int(best_checkpoint["epoch"])
        if history_path.exists():
            import json

            history = json.loads(history_path.read_text(encoding="utf-8"))
        print("[resume] epoch=%s" % start_epoch, flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, scaler, device, args)
        with torch.no_grad():
            val_metrics = run_epoch(model, val_loader, None, scaler, device, args)
        if not all(math.isfinite(value) for value in list(train_metrics.values()) + list(val_metrics.values())):
            raise RuntimeError("NaN/Inf detected at epoch %s" % epoch)
        scheduler.step(val_metrics["loss"])
        row = {
            "epoch": epoch,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(row)
        print(
            "[epoch %03d] train=%.6f val=%.6f val_global_l1=%.6f val_anatomy_dice_loss=%.6f"
            % (epoch, train_metrics["loss"], val_metrics["loss"], val_metrics["global_l1"], val_metrics["anatomy_dice_loss"]),
            flush=True,
        )
        if val_metrics["loss"] < best_val - args.min_delta:
            best_val = val_metrics["loss"]
            best_epoch = epoch
            stale = 0
            save_checkpoint(output_dir / "best.pt", model, optimizer, scheduler, epoch, val_metrics, args, provenance)
        else:
            stale += 1
        save_checkpoint(last_path, model, optimizer, scheduler, epoch, val_metrics, args, provenance)
        write_json(history_path, history)
        if stale >= args.patience:
            print("[early-stop] epoch=%s best_epoch=%s" % (epoch, best_epoch), flush=True)
            break

    write_json(
        output_dir / "training_summary.json",
        {
            "schema_version": "step19_external_anatomy_v1",
            "status": "TRAINING_COMPLETE",
            "phase": args.phase,
            "initialization": args.initialization,
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "epochs_completed": len(history),
            "best_checkpoint_sha256": sha256_file(output_dir / "best.pt"),
            "manifest_sha256": provenance["manifest_sha256"],
            "test_used": False,
            "next_required_step": "fixed_validation_evaluation",
        },
    )
    print("[done] %s" % output_dir, flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Train the Step19 external anatomy transfer ablation.")
    result.add_argument("--phase", choices=("external_pretrain", "bonbid_finetune"), required=True)
    result.add_argument("--initialization", choices=("scratch", "transfer"), default="scratch")
    result.add_argument("--run-name", required=True)
    result.add_argument("--manifest", type=Path, required=True)
    result.add_argument("--audit-contract", type=Path, required=True)
    result.add_argument("--pretrained-checkpoint", type=Path)
    result.add_argument("--output-dir", type=Path, default=REPO_ROOT / "code/ultra/19_external_anatomy_pretraining/outputs")
    result.add_argument("--target-shape", type=int, nargs=3, default=(128, 128, 128))
    result.add_argument("--base-channels", type=int, default=24)
    result.add_argument("--latent-channels", type=int, default=2)
    result.add_argument("--epochs", type=int, default=100)
    result.add_argument("--patience", type=int, default=20)
    result.add_argument("--lr-patience", type=int, default=8)
    result.add_argument("--min-delta", type=float, default=1e-5)
    result.add_argument("--batch-size", type=int, default=1)
    result.add_argument("--gradient-accumulation-steps", type=int, default=4)
    result.add_argument("--learning-rate", type=float, default=1e-4)
    result.add_argument("--min-learning-rate", type=float, default=1e-6)
    result.add_argument("--weight-decay", type=float, default=1e-4)
    result.add_argument("--foreground-loss-weight", type=float, default=0.5)
    result.add_argument("--lesion-loss-weight", type=float, default=4.0)
    result.add_argument("--gradient-loss-weight", type=float, default=1.0)
    result.add_argument("--high-frequency-loss-weight", type=float, default=0.75)
    result.add_argument("--anatomy-bce-weight", type=float, default=0.25)
    result.add_argument("--anatomy-dice-weight", type=float, default=0.5)
    result.add_argument("--lesion-boundary-loss-weight", type=float, default=0.15)
    result.add_argument("--lesion-contrast-loss-weight", type=float, default=0.5)
    result.add_argument("--kl-weight", type=float, default=1e-5)
    result.add_argument("--percentile-low", type=float, default=1.0)
    result.add_argument("--percentile-high", type=float, default=99.0)
    result.add_argument("--grad-clip", type=float, default=1.0)
    result.add_argument("--num-workers", type=int, default=0)
    result.add_argument("--diagnostic-subset", action="store_true")
    result.add_argument("--max-train-cases", type=int)
    result.add_argument("--max-val-cases", type=int)
    result.add_argument("--seed", type=int, default=20260728)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    result.add_argument("--amp", action="store_true", default=True)
    result.add_argument("--no-amp", dest="amp", action="store_false")
    result.add_argument("--deterministic", action="store_true", default=True)
    result.add_argument("--non-deterministic", dest="deterministic", action="store_false")
    result.add_argument("--resume", action="store_true")
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
