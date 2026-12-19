#!/usr/bin/env python3
"""Train-only fold smoke for the deterministic Step19G Mid32 refiner."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
STEP_ROOT = HERE.parent
ULTRA_ROOT = STEP_ROOT.parent
STEP19C_ROOT = ULTRA_ROOT / "19c_three_scale_anatomy_generation"
STEP19B_ROOT = ULTRA_ROOT / "19b_external_anatomy_generation"
STEP19E_ROOT = ULTRA_ROOT / "19e_decoded_edge_guided_refiner"
STEP19F_ROOT = ULTRA_ROOT / "19f_train_only_oof_gain_calibration"
for path in (
    HERE,
    STEP19C_ROOT / "scripts",
    STEP19B_ROOT / "scripts",
    ULTRA_ROOT / "19d_deterministic_paired_high_frequency_refiner/scripts",
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from mid32_refiner_common import (  # noqa: E402
    STAGE,
    DeterministicMid32Refiner,
    combined_loss,
    decoded_paired_terms,
    fold_normalization,
    model_config,
)
from mid32_common import project_q2  # noqa: E402
from audit_stage1_low16 import load_autoencoder  # noqa: E402
from common import (  # noqa: E402
    atomic_torch_save,
    set_global_seed,
    sha256_file,
    torch_load_compatible,
    write_json,
)
from three_scale_common import load_json, repo_path  # noqa: E402

SMOKE_STATUS = "STEP19G_TRAIN_ONLY_FOLD_SMOKE_COMPLETE_REQUIRES_AUDIT"
EXPECTED_INIT_SHA256 = "18401BDF3BF3619E45FE35F0623E9C5638D21CD596FAB8DA049DEAB82B22A1B0"


class FoldDataset(Dataset):
    def __init__(self, payload: Dict[str, Any], oof_by_source: Dict[int, torch.Tensor], indices: List[int]):
        self.payload = payload
        self.oof_by_source = oof_by_source
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        source = self.indices[item]
        return (
            self.payload["mid_residual32_targets"][source],
            self.payload["low16_targets"][source],
            self.oof_by_source[source],
            self.payload["conditions_32"][source],
            self.payload["high_residual64_targets"][source],
            torch.tensor(source),
        )


def verify_inputs(args: argparse.Namespace) -> Dict[str, Any]:
    closure = load_json(args.step19f_closure)
    required_closure = {
        "status": "FROZEN_VALIDATION_FAIL_SELECTED_GAIN_EQUIVALENT_TO_STEP19E",
        "selected_gain": 1.0,
        "quality_claim_authorized": False,
        "validation_tuning_authorized": False,
        "test_used": False,
        "next_stage": "redesign_mid32_low_frequency_anatomy_generation",
    }
    if any(closure.get(key) != value for key, value in required_closure.items()):
        raise RuntimeError("Step19F closure does not authorize Mid32 redesign")

    build = load_json(args.build_summary)
    audit = load_json(args.dataset_audit)
    dataset_hash = sha256_file(args.dataset)
    if build.get("status") != "BUILD_PASS_REQUIRES_INDEPENDENT_AUDIT" or build.get("output_sha256") != dataset_hash:
        raise RuntimeError("Step19C dataset/build binding changed")
    if audit.get("status") != "NUMERIC_PASS_READY_FOR_MID32_MODEL_SMOKE" or audit.get("flags") != []:
        raise RuntimeError("Step19C dataset audit is not PASS")
    if audit.get("dataset_sha256") != dataset_hash or audit.get("test_used") is not False:
        raise RuntimeError("Step19C dataset audit changed or used test")
    payload = torch_load_compatible(args.dataset, "cpu")
    isolation = payload.get("test_isolation") or {}
    if isolation.get("test_physically_excluded_from_payload") is not True:
        raise RuntimeError("Step19G requires physical test exclusion")
    train_indices = [int(value) for value in payload["split_indices"]["train"]]
    if len(train_indices) != 56:
        raise RuntimeError("Step19G requires exactly 56 train cases")

    oof_gate = load_json(args.stage1_oof_gate)
    required_oof_gate = {
        "gate": "step19b_stage1_crossfit_oof_visual",
        "status": "PASS",
        "manual_decision": True,
        "stage2_authorized": True,
        "test_used": False,
    }
    if any(oof_gate.get(key) != value for key, value in required_oof_gate.items()):
        raise RuntimeError("Frozen Stage1 OOF gate changed")
    if oof_gate.get("oof_payload_sha256") != sha256_file(args.stage1_oof_payload):
        raise RuntimeError("Stage1 OOF payload/gate hash mismatch")
    if oof_gate.get("audit_summary_sha256") != sha256_file(args.stage1_oof_audit):
        raise RuntimeError("Stage1 OOF audit/gate hash mismatch")
    oof_audit = load_json(args.stage1_oof_audit)
    if oof_audit.get("status") != "NUMERIC_PASS_REQUIRES_OOF_VISUAL_REVIEW" or oof_audit.get("flags") != []:
        raise RuntimeError("Stage1 OOF numeric audit is not PASS")
    if oof_audit.get("official_validation_used") is not False or oof_audit.get("test_used") is not False:
        raise RuntimeError("Stage1 OOF used validation or test")

    oof = torch_load_compatible(args.stage1_oof_payload, "cpu")
    required_oof = {
        "status": "OOF_EXPORT_REQUIRES_INDEPENDENT_AUDIT",
        "official_validation_used": False,
        "test_used": False,
    }
    if any(oof.get(key) != value for key, value in required_oof.items()):
        raise RuntimeError("Stage1 OOF payload contract changed")
    if tuple(oof["oof_low"].shape) != (56, 2, 16, 16, 16) or not torch.isfinite(oof["oof_low"]).all():
        raise RuntimeError("Stage1 OOF low tensor changed")
    metadata = oof.get("metadata") or []
    if len(metadata) != 56:
        raise RuntimeError("Stage1 OOF metadata count changed")
    oof_by_source: Dict[int, torch.Tensor] = {}
    for position, row in enumerate(metadata):
        source = int(row["source_index"])
        subject = str(row["subject_id"])
        if source not in train_indices or payload["metadata"][source].get("split") != "train":
            raise RuntimeError("Stage1 OOF left the train split")
        if str(payload["metadata"][source]["subject_id"]) != subject:
            raise RuntimeError("Stage1 OOF subject identity changed")
        if int(row["oof_fold"]) != int(payload["oof_fold_assignment"][subject]):
            raise RuntimeError("Stage1 OOF fold assignment changed")
        if subject in set(row.get("fit_subjects", [])):
            raise RuntimeError("Stage1 OOF subject leakage detected")
        oof_by_source[source] = oof["oof_low"][position].float()
    if set(oof_by_source) != set(train_indices):
        raise RuntimeError("Stage1 OOF does not cover all train cases exactly once")

    calibration = load_json(args.step19f_calibration_summary)
    if closure.get("evidence_sha256", {}).get("calibration_summary") != sha256_file(args.step19f_calibration_summary):
        raise RuntimeError("Step19F closure/calibration binding changed")
    init_hash = sha256_file(args.init_checkpoint)
    if init_hash != EXPECTED_INIT_SHA256 or calibration.get("step19e_checkpoint_sha256") != init_hash:
        raise RuntimeError("Step19E warm-start checkpoint changed")
    edge_gate = load_json(args.edge_gate)
    if edge_gate.get("status") != "PASS" or edge_gate.get("oracle_high64_refiner_promoted") is not True:
        raise RuntimeError("Step19E oracle prior is not PASS")
    if edge_gate.get("full_chain_quality_claim_authorized") is not False or edge_gate.get("test_used") is not False:
        raise RuntimeError("Step19E gate over-authorized or used test")
    init = torch_load_compatible(args.init_checkpoint, "cpu")
    if init.get("test_used") is not False or init.get("autoencoder_sha256") != sha256_file(args.autoencoder):
        raise RuntimeError("Step19E checkpoint/autoencoder binding changed")

    assignment = payload.get("oof_fold_assignment") or {}
    fit_indices = [
        index for index in train_indices
        if int(assignment[str(payload["metadata"][index]["subject_id"])]) != args.fold
    ]
    heldout_indices = [
        index for index in train_indices
        if int(assignment[str(payload["metadata"][index]["subject_id"])]) == args.fold
    ]
    expected_heldout = 12 if args.fold == 4 else 11
    if len(fit_indices) != 56 - expected_heldout or len(heldout_indices) != expected_heldout:
        raise RuntimeError("Frozen Step19G fold counts changed")
    return {
        "payload": payload,
        "oof_by_source": oof_by_source,
        "fit_indices": fit_indices,
        "heldout_indices": heldout_indices,
        "init_checkpoint": init,
        "evidence_hashes": {
            "step19f_closure_sha256": sha256_file(args.step19f_closure),
            "step19f_calibration_summary_sha256": sha256_file(args.step19f_calibration_summary),
            "step19c_dataset_sha256": dataset_hash,
            "step19c_build_summary_sha256": sha256_file(args.build_summary),
            "step19c_dataset_audit_sha256": sha256_file(args.dataset_audit),
            "stage1_oof_gate_sha256": sha256_file(args.stage1_oof_gate),
            "stage1_oof_audit_sha256": sha256_file(args.stage1_oof_audit),
            "stage1_oof_payload_sha256": sha256_file(args.stage1_oof_payload),
            "step19e_edge_gate_sha256": sha256_file(args.edge_gate),
            "step19e_checkpoint_sha256": init_hash,
            "autoencoder_sha256": sha256_file(args.autoencoder),
        },
    }


def flip_batch(values: List[torch.Tensor], probability: float) -> List[torch.Tensor]:
    if probability <= 0:
        return values
    selected = torch.rand((values[0].shape[0],), device=values[0].device) < probability
    outputs = [value.clone() for value in values]
    if selected.any():
        for value in outputs:
            value[selected] = torch.flip(value[selected], dims=(2,))
    return outputs


def make_scaler(device: torch.device, enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler(device.type, enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def scalar_rows(values: Dict[str, torch.Tensor]) -> Dict[str, float]:
    return {key: float(value.detach().cpu()) for key, value in values.items()}


def mean_rows(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        raise RuntimeError("Step19G processed no batches")
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def forward_losses(
    model: DeterministicMid32Refiner,
    autoencoder: torch.nn.Module,
    batch,
    low_mean: torch.Tensor,
    low_std: torch.Tensor,
    residual_scale: torch.Tensor,
    parent_mean: torch.Tensor,
    parent_std: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
    training: bool,
) -> Dict[str, torch.Tensor]:
    target_raw, true_low, oof_low, condition, true_high, _ = [
        value.to(device, non_blocking=True).float() for value in batch
    ]
    if training:
        target_raw, true_low, oof_low, condition, true_high = flip_batch(
            [target_raw, true_low, oof_low, condition, true_high],
            args.flip_probability,
        )
    target_normalized = project_q2(target_raw / residual_scale)
    prediction_true = model((true_low - low_mean) / low_std, condition)
    prediction_oof = model((oof_low - low_mean) / low_std, condition)
    prediction_raw = project_q2(prediction_true) * residual_scale
    decoded = decoded_paired_terms(
        autoencoder,
        prediction_raw,
        target_raw,
        true_low,
        true_high,
        parent_mean,
        parent_std,
        training,
    )
    return combined_loss(
        prediction_true,
        prediction_oof,
        target_normalized,
        condition,
        residual_scale,
        decoded,
        args,
    )


def train_epoch(
    model,
    ema,
    autoencoder,
    loader,
    optimizer,
    scaler,
    low_mean,
    low_std,
    residual_scale,
    parent_mean,
    parent_std,
    device,
    args,
):
    model.train(True)
    optimizer.zero_grad(set_to_none=True)
    rows: List[Dict[str, float]] = []
    for batch_index, batch in enumerate(loader):
        with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
            losses = forward_losses(
                model, autoencoder, batch, low_mean, low_std, residual_scale,
                parent_mean, parent_std, device, args, True,
            )
        group_start = (batch_index // args.gradient_accumulation_steps) * args.gradient_accumulation_steps
        group_size = min(args.gradient_accumulation_steps, len(loader) - group_start)
        scaler.scale(losses["total"] / group_size).backward()
        if (batch_index + 1) % args.gradient_accumulation_steps == 0 or batch_index + 1 == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                for ema_parameter, parameter in zip(ema.parameters(), model.parameters()):
                    ema_parameter.lerp_(parameter, 1.0 - args.ema_decay)
                for ema_buffer, buffer in zip(ema.buffers(), model.buffers()):
                    ema_buffer.copy_(buffer)
        rows.append(scalar_rows(losses))
    return mean_rows(rows)


@torch.inference_mode()
def validate(
    model,
    autoencoder,
    loader,
    low_mean,
    low_std,
    residual_scale,
    parent_mean,
    parent_std,
    device,
    args,
):
    model.eval()
    rows = []
    for batch in loader:
        losses = forward_losses(
            model, autoencoder, batch, low_mean, low_std, residual_scale,
            parent_mean, parent_std, device, args, False,
        )
        rows.append(scalar_rows(losses))
    return mean_rows(rows)


def checkpoint_state(model, ema, epoch, args, verified, low_mean, low_std, residual_scale):
    return {
        "stage": STAGE,
        "status": "SMOKE_CHECKPOINT_NOT_QUALITY_EVIDENCE",
        "epoch": epoch,
        "fold": args.fold,
        "model_state": model.state_dict(),
        "ema_model_state": ema.state_dict(),
        "model_config": model_config(model),
        "normalization": {
            "scope": "fit_subjects_only",
            "low16_mean": low_mean.detach().cpu().flatten().tolist(),
            "low16_std": low_std.detach().cpu().flatten().tolist(),
            "mid_residual32_rms": residual_scale.detach().cpu().flatten().tolist(),
        },
        "loss_contract": {
            "paired_branch": "true_low16_to_true_mid32_with_frozen_AE_full_MRI_supervision",
            "oof_branch": "same_condition_prediction_consistency_only_no_random_paired_target_claim",
            "oof_consistency_weight": args.oof_consistency_weight,
            "decoded_mae_weight": args.decoded_mae_weight,
            "decoded_gradient_weight": args.decoded_gradient_weight,
            "decoded_high_frequency_weight": args.decoded_high_frequency_weight,
            "decoded_energy_weight": args.decoded_energy_weight,
        },
        "warm_start_checkpoint_sha256": verified["evidence_hashes"]["step19e_checkpoint_sha256"],
        "evidence_hashes": verified["evidence_hashes"],
        "official_validation_samples_loaded": False,
        "official_validation_used_for_step19g_selection": False,
        "upstream_validation_selected_warm_start": True,
        "upstream_validation_failure_used_as_redesign_trigger": True,
        "future_quality_claim_requires_new_external_holdout": True,
        "test_access_authorized": False,
        "test_used": False,
    }


def train(args: argparse.Namespace) -> None:
    if not args.smoke:
        raise RuntimeError("Step19G currently authorizes train-only smoke only")
    if args.fold not in range(5):
        raise ValueError("fold must be 0..4")
    if args.epochs != 2 or args.base_channels != 24 or args.seed != 20260760:
        raise ValueError("Frozen Step19G smoke requires epochs=2, base_channels=24, seed=20260760")
    if args.max_fit_cases < 1 or args.max_heldout_cases < 1:
        raise ValueError("Step19G smoke requires explicit positive case limits")

    run_dir = args.output_dir / args.run_name
    if run_dir.exists() and any(run_dir.iterdir()):
        raise RuntimeError("Step19G output is non-empty: %s" % run_dir)
    set_global_seed(args.seed, True)
    verified = verify_inputs(args)
    payload = verified["payload"]
    fit_indices = verified["fit_indices"][:args.max_fit_cases]
    heldout_indices = verified["heldout_indices"][:args.max_heldout_cases]
    device = torch.device(args.device)

    low_mean, low_std, residual_scale = fold_normalization(payload, verified["fit_indices"], device)
    parent = payload["normalization"]["parent"]
    parent_mean = torch.as_tensor(parent["channel_mean"], device=device).view(1, 2, 1, 1, 1)
    parent_std = torch.as_tensor(parent["channel_std"], device=device).view(1, 2, 1, 1, 1)

    fit_loader = DataLoader(
        FoldDataset(payload, verified["oof_by_source"], fit_indices),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=args.device.startswith("cuda"),
    )
    heldout_loader = DataLoader(
        FoldDataset(payload, verified["oof_by_source"], heldout_indices),
        batch_size=args.validation_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=args.device.startswith("cuda"),
    )

    model = DeterministicMid32Refiner(
        base_channels=args.base_channels,
        dropout=args.dropout,
        use_checkpoint=args.activation_checkpointing,
    ).to(device)
    init = verified["init_checkpoint"]
    model.load_state_dict(init["ema_model_state"], strict=True)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    autoencoder = load_autoencoder(args.autoencoder, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs),
        eta_min=args.learning_rate * args.minimum_learning_rate_fraction,
    )
    scaler = make_scaler(device, args.amp and device.type == "cuda")

    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=False)
    history = []
    baseline = validate(
        ema, autoencoder, heldout_loader, low_mean, low_std, residual_scale,
        parent_mean, parent_std, device, args,
    )
    best = baseline["total"]
    best_epoch = 0
    atomic_torch_save(
        checkpoint_state(model, ema, 0, args, verified, low_mean, low_std, residual_scale),
        run_dir / "checkpoints/best.pt",
    )
    history.append({"epoch": 0, "training": None, "heldout": baseline, "selection_score": best})

    for epoch in range(1, args.epochs + 1):
        training = train_epoch(
            model, ema, autoencoder, fit_loader, optimizer, scaler, low_mean, low_std,
            residual_scale, parent_mean, parent_std, device, args,
        )
        scheduler.step()
        heldout = validate(
            ema, autoencoder, heldout_loader, low_mean, low_std, residual_scale,
            parent_mean, parent_std, device, args,
        )
        score = heldout["total"]
        history.append({
            "epoch": epoch,
            "training": training,
            "heldout": heldout,
            "selection_score": score,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        })
        print(
            "[epoch %d] train=%.6f heldout=%.6f decoded_grad=%.6f oof_consistency=%.6f"
            % (epoch, training["total"], score, heldout["decoded_gradient_l1"], heldout["oof_consistency"]),
            flush=True,
        )
        if score < best:
            best = score
            best_epoch = epoch
            atomic_torch_save(
                checkpoint_state(model, ema, epoch, args, verified, low_mean, low_std, residual_scale),
                run_dir / "checkpoints/best.pt",
            )

    checkpoint_path = run_dir / "checkpoints/best.pt"
    write_json(run_dir / "training_history.json", history)
    write_json(run_dir / "run_contract.json", {
        "stage": STAGE,
        "mode": "train_only_fold_smoke",
        "run_name": args.run_name,
        "fold": args.fold,
        "seed": args.seed,
        "fit_subjects": [str(payload["metadata"][index]["subject_id"]) for index in fit_indices],
        "heldout_subjects": [str(payload["metadata"][index]["subject_id"]) for index in heldout_indices],
        "full_fold_fit_count": len(verified["fit_indices"]),
        "full_fold_heldout_count": len(verified["heldout_indices"]),
        "wrong_pairing_removed": True,
        "stochastic_mid32_sampling": False,
        "reproducibility": "seeded; CUDA avg_pool3d and trilinear-upsample backward are not bitwise deterministic",
        "warm_start": "Step19E oracle-PASS deterministic edge prior",
        "evidence_hashes": verified["evidence_hashes"],
        "quality_claim_authorized": False,
        "official_validation_samples_loaded": False,
        "official_validation_used_for_step19g_selection": False,
        "upstream_validation_selected_warm_start": True,
        "future_quality_claim_requires_new_external_holdout": True,
        "test_access_authorized": False,
        "test_used": False,
    })
    write_json(run_dir / "training_summary.json", {
        "status": SMOKE_STATUS,
        "epochs_completed": args.epochs,
        "baseline_heldout": baseline,
        "best_epoch": best_epoch,
        "best_selection_score": best,
        "best_checkpoint": repo_path(checkpoint_path),
        "best_checkpoint_sha256": sha256_file(checkpoint_path),
        "fit_case_count": len(fit_indices),
        "heldout_case_count": len(heldout_indices),
        "engineering_smoke_only": True,
        "formal_crossfit_authorized": False,
        "quality_claim_authorized": False,
        "official_validation_samples_loaded": False,
        "official_validation_used_for_step19g_selection": False,
        "upstream_validation_selected_warm_start": True,
        "future_quality_claim_requires_new_external_holdout": True,
        "test_access_authorized": False,
        "test_used": False,
        "next_step": "independent_smoke_checkpoint_and_metric_audit",
        "implementation_hashes": {
            "trainer_sha256": sha256_file(Path(__file__).resolve()),
            "common_sha256": sha256_file(Path(__file__).with_name("mid32_refiner_common.py")),
        },
    })
    print("[done] Step19G train-only fold smoke -> %s" % run_dir, flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--dataset", type=Path, default=STEP19C_ROOT / "dataset/step19c_three_scale_latents.pt")
    result.add_argument("--build-summary", type=Path, default=STEP19C_ROOT / "dataset/build_summary.json")
    result.add_argument("--dataset-audit", type=Path, default=STEP19C_ROOT / "audit/dataset_contract/audit_summary.json")
    result.add_argument("--stage1-oof-payload", type=Path, default=STEP19B_ROOT / "oof/step19b_stage1_crossfit_v1/stage1_train_oof_low.pt")
    result.add_argument("--stage1-oof-audit", type=Path, default=STEP19B_ROOT / "evaluation/step19b_stage1_crossfit_oof_gate/stage1_oof_audit_summary.json")
    result.add_argument("--stage1-oof-gate", type=Path, default=STEP19B_ROOT / "evaluation/step19b_stage1_crossfit_oof_gate/OOF_VISUAL_GATE.json")
    result.add_argument("--step19f-closure", type=Path, default=STEP19F_ROOT / "evaluation/step19f_selected_gain_frozen_validation_v1/FROZEN_VALIDATION_CLOSURE.json")
    result.add_argument("--step19f-calibration-summary", type=Path, default=STEP19F_ROOT / "calibration/step19f_oof_gain_calibration_v1/step19f_oof_gain_calibration_summary.json")
    result.add_argument("--edge-gate", type=Path, default=STEP19E_ROOT / "evaluation/step19e_edge_bc24_fp32_seed20260740_val_gate/EDGE_VISUAL_GATE.json")
    result.add_argument("--init-checkpoint", type=Path, default=STEP19E_ROOT / "outputs/step19e_edge_bc24_fp32_seed20260740/checkpoints/best.pt")
    result.add_argument("--autoencoder", type=Path, default=STEP19B_ROOT / "integration/step19b_bonbid_autoencoder.pt")
    result.add_argument("--output-dir", type=Path, default=STEP_ROOT / "outputs")
    result.add_argument("--run-name", required=True)
    result.add_argument("--smoke", action="store_true")
    result.add_argument("--fold", type=int, default=0)
    result.add_argument("--epochs", type=int, default=2)
    result.add_argument("--batch-size", type=int, default=1)
    result.add_argument("--validation-batch-size", type=int, default=1)
    result.add_argument("--gradient-accumulation-steps", type=int, default=1)
    result.add_argument("--base-channels", type=int, default=24)
    result.add_argument("--dropout", type=float, default=0.05)
    result.add_argument("--learning-rate", type=float, default=2e-5)
    result.add_argument("--minimum-learning-rate-fraction", type=float, default=0.10)
    result.add_argument("--weight-decay", type=float, default=1e-5)
    result.add_argument("--grad-clip", type=float, default=1.0)
    result.add_argument("--ema-decay", type=float, default=0.995)
    result.add_argument("--charbonnier-epsilon", type=float, default=1e-3)
    result.add_argument("--gradient-weight", type=float, default=0.5)
    result.add_argument("--correlation-weight", type=float, default=0.1)
    result.add_argument("--outside-support-weight", type=float, default=0.1)
    result.add_argument("--oof-consistency-weight", type=float, default=0.25)
    result.add_argument("--decoded-mae-weight", type=float, default=0.5)
    result.add_argument("--decoded-gradient-weight", type=float, default=2.0)
    result.add_argument("--decoded-high-frequency-weight", type=float, default=1.0)
    result.add_argument("--decoded-energy-weight", type=float, default=4.0)
    result.add_argument("--flip-probability", type=float, default=0.25)
    result.add_argument("--max-fit-cases", type=int, default=4)
    result.add_argument("--max-heldout-cases", type=int, default=2)
    result.add_argument("--seed", type=int, required=True)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    result.add_argument("--amp", action="store_true", default=False)
    result.add_argument("--no-amp", dest="amp", action="store_false")
    result.add_argument("--activation-checkpointing", action="store_true", default=True)
    result.add_argument("--no-activation-checkpointing", dest="activation_checkpointing", action="store_false")
    return result


if __name__ == "__main__":
    train(parser().parse_args())