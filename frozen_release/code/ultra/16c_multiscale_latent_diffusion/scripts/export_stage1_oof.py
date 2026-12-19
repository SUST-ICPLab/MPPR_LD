#!/usr/bin/env python3
"""Generate exactly one leakage-free Stage 1 OOF low for every training subject."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import torch

from common import atomic_torch_save, sha256_file, torch_load_compatible, write_json
from crossfit_common import (
    CROSSFIT_FOLDS,
    CROSSFIT_SAMPLING_SEEDS,
    CROSSFIT_STAGE,
    CROSSFIT_TARGET_UPDATES,
    fold_indices,
    fold_normalization,
    subject_ids,
    verify_promotion,
)
from stage1_common import CosineVSchedule, build_model, ddim_v_sample, denormalize_low, verify_phase_a


REPO_ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent


def export(args: argparse.Namespace) -> None:
    if args.ddim_steps != 100 or args.guidance_scale != 1.5 or args.amp:
        raise ValueError("Formal OOF export is frozen to DDIM100, guidance=1.5 and FP32.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("OOF output directory is non-empty: %s" % args.output_dir)
    device = torch.device(args.device)
    montages = {"sagittal": args.scale_montage_sagittal, "coronal": args.scale_montage_coronal, "axial": args.scale_montage_axial}
    payload, phase_hashes = verify_phase_a(
        args.dataset, args.numeric_audit, args.support_gate, args.support_montage,
        args.scale_summary, args.scale_metrics, montages, args.scale_gate,
        args.autoencoder_checkpoint, args.autoencoder_implementation, args.latent_path,
    )
    verify_promotion(args.promotion, args.gate_a, args.gate_b, phase_hashes)
    metadata = payload["metadata"]
    train_indices = [int(value) for value in payload["split_indices"]["train"]]
    low = payload["low_targets"].float()
    conditions = payload["conditions_16"].float()
    by_source: Dict[int, Dict[str, Any]] = {}
    checkpoint_rows: List[Dict[str, Any]] = []

    for fold in range(CROSSFIT_FOLDS):
        checkpoint_path = args.checkpoint_root / (args.run_template.format(fold=fold)) / "checkpoints/final.pt"
        state = torch_load_compatible(checkpoint_path, device)
        contract = state.get("run_contract") or {}
        fit_indices, heldout_indices = fold_indices(payload, fold)
        expected_impl = {
            "stage1_common_sha256": sha256_file(HERE / "stage1_common.py"),
            "base_training_sha256": sha256_file(HERE / "train_stage1_low16.py"),
            "crossfit_common_sha256": sha256_file(HERE / "crossfit_common.py"),
            "train_crossfit_sha256": sha256_file(HERE / "train_stage1_crossfit.py"),
        }
        if state.get("stage") != CROSSFIT_STAGE or int(state.get("fold", -1)) != fold:
            raise RuntimeError("Wrong cross-fit checkpoint identity for fold %d." % fold)
        if int(state.get("completed_optimizer_updates", -1)) != CROSSFIT_TARGET_UPDATES:
            raise RuntimeError("Fold %d did not complete the frozen update budget." % fold)
        if contract.get("formal") is not True or contract.get("phase_a_hashes") != phase_hashes:
            raise RuntimeError("Fold %d is non-formal or from another Phase-A chain." % fold)
        if contract.get("promotion_sha256") != sha256_file(args.promotion):
            raise RuntimeError("Fold %d was trained before another promotion record." % fold)
        if contract.get("implementation_hashes") != expected_impl:
            raise RuntimeError("Fold %d training implementation changed." % fold)
        crossfit = contract.get("crossfit") or {}
        if crossfit.get("fit_subjects") != subject_ids(metadata, fit_indices) or crossfit.get("heldout_subjects") != subject_ids(metadata, heldout_indices):
            raise RuntimeError("Fold %d fit/heldout identities changed." % fold)
        if crossfit.get("heldout_used_for_training") is not False or crossfit.get("heldout_used_for_checkpoint_selection") is not False or crossfit.get("official_validation_used") is not False:
            raise RuntimeError("Fold %d does not prove leakage-free selection." % fold)
        mean_cpu, std_cpu = fold_normalization(low, fit_indices)
        stored_mean = torch.tensor(contract["normalization"]["low_mean"]).view_as(mean_cpu)
        stored_std = torch.tensor(contract["normalization"]["low_std"]).view_as(std_cpu)
        if not torch.equal(mean_cpu, stored_mean) or not torch.equal(std_cpu, stored_std):
            raise RuntimeError("Fold %d normalization is not the exact fit-only recomputation." % fold)

        model = build_model(state["model_config"], use_checkpoint=False).to(device)
        model.load_state_dict(state["ema_model_state"], strict=True)
        model.eval().requires_grad_(False)
        diffusion = contract["diffusion"]
        schedule = CosineVSchedule(int(diffusion["timesteps"]), device, float(diffusion["cosine_offset"]))
        cond = conditions[heldout_indices].to(device)
        null_cond = cond.clone()
        null_cond[:, 0:2] = 0
        generator = torch.Generator(device=device).manual_seed(CROSSFIT_SAMPLING_SEEDS[fold])
        initial = torch.randn((len(heldout_indices), 2, 16, 16, 16), generator=generator, device=device)
        print("[OOF fold %d] subjects=%d seed=%d" % (fold, len(heldout_indices), CROSSFIT_SAMPLING_SEEDS[fold]), flush=True)
        matched_norm = ddim_v_sample(model, schedule, cond, initial.clone(), args.ddim_steps, args.guidance_scale, False).cpu()
        null_norm = ddim_v_sample(model, schedule, null_cond, initial.clone(), args.ddim_steps, args.guidance_scale, False).cpu()
        matched = denormalize_low(matched_norm, mean_cpu, std_cpu)
        null = denormalize_low(null_norm, mean_cpu, std_cpu)
        checkpoint_sha = sha256_file(checkpoint_path)
        checkpoint_rows.append({
            "fold": fold, "checkpoint": str(checkpoint_path).replace("\\", "/"),
            "checkpoint_sha256": checkpoint_sha, "training_seed": contract["training"]["seed"],
            "fit_count": len(fit_indices), "heldout_count": len(heldout_indices),
            "sampling_seed": CROSSFIT_SAMPLING_SEEDS[fold],
        })
        for position, source_index in enumerate(heldout_indices):
            if source_index in by_source:
                raise RuntimeError("Subject received more than one OOF prediction.")
            by_source[source_index] = {
                "normalized": matched_norm[position], "low": matched[position],
                "null_normalized": null_norm[position], "null_low": null[position],
                "mean": mean_cpu[0, :, 0, 0, 0], "std": std_cpu[0, :, 0, 0, 0],
                "fold": fold, "sampling_seed": CROSSFIT_SAMPLING_SEEDS[fold],
                "checkpoint": str(checkpoint_path).replace("\\", "/"), "checkpoint_sha256": checkpoint_sha,
                "fit_subjects": subject_ids(metadata, fit_indices),
            }
        del model, state
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if set(by_source) != set(train_indices):
        raise RuntimeError("OOF export does not cover exactly all 56 training subjects.")
    rows: List[Dict[str, Any]] = []
    for output_index, source_index in enumerate(train_indices):
        item = by_source[source_index]
        row = metadata[source_index]
        rows.append({
            "output_index": output_index, "source_index": source_index,
            "subject_id": str(row["subject_id"]), "split": "train", "oof_fold": item["fold"],
            "sampling_seed": item["sampling_seed"], "checkpoint": item["checkpoint"],
            "checkpoint_sha256": item["checkpoint_sha256"], "fit_subjects": item["fit_subjects"],
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "stage1_train_oof_low.pt"
    atomic_torch_save({
        "stage": CROSSFIT_STAGE,
        "status": "OOF_EXPORT_REQUIRES_INDEPENDENT_AUDIT",
        "oof_low_normalized": torch.stack([by_source[index]["normalized"] for index in train_indices]),
        "oof_low": torch.stack([by_source[index]["low"] for index in train_indices]),
        "lesion_null_low_normalized": torch.stack([by_source[index]["null_normalized"] for index in train_indices]),
        "lesion_null_low": torch.stack([by_source[index]["null_low"] for index in train_indices]),
        "fold_low_mean": torch.stack([by_source[index]["mean"] for index in train_indices]),
        "fold_low_std": torch.stack([by_source[index]["std"] for index in train_indices]),
        "conditions_16": conditions[train_indices],
        "metadata": rows, "checkpoints": checkpoint_rows,
        "ddim_steps": args.ddim_steps, "guidance_scale": args.guidance_scale,
        "sampler": "deterministic_ddim_v_eta0", "precision": "fp32",
        "promotion_sha256": sha256_file(args.promotion), "phase_a_hashes": phase_hashes,
        "implementation_hashes": {
            "stage1_common_sha256": sha256_file(HERE / "stage1_common.py"),
            "crossfit_common_sha256": sha256_file(HERE / "crossfit_common.py"),
            "train_crossfit_sha256": sha256_file(HERE / "train_stage1_crossfit.py"),
            "export_oof_sha256": sha256_file(Path(__file__).resolve()),
        },
        "random_generated_to_real_paired_error_is_valid": False,
        "official_validation_used": False, "test_used": False,
    }, output_path)
    write_json(args.output_dir / "oof_export_summary.json", {
        "status": "OOF_EXPORT_REQUIRES_INDEPENDENT_AUDIT",
        "subject_count": 56, "fold_counts": [sum(row["oof_fold"] == fold for row in rows) for fold in range(5)],
        "ddim_steps": args.ddim_steps, "guidance_scale": args.guidance_scale, "precision": "fp32",
        "payload": output_path, "payload_sha256": sha256_file(output_path),
        "promotion_sha256": sha256_file(args.promotion), "checkpoints": checkpoint_rows,
        "official_validation_used": False, "test_used": False,
        "warning": "OOF draws are stochastic conditions, not paired estimates of each subject's real low latent.",
    })
    print("[done] 56 train-only OOF low -> %s" % output_path, flush=True)


def parser() -> argparse.ArgumentParser:
    root = REPO_ROOT / "code/ultra/16c_multiscale_latent_diffusion"
    p = argparse.ArgumentParser(description="Export 56 leakage-free Stage 1 OOF lows.")
    p.add_argument("--checkpoint-root", type=Path, default=root / "outputs")
    p.add_argument("--run-template", default="step16c_stage1_crossfit_fold{fold}")
    p.add_argument("--output-dir", type=Path, default=root / "oof/step16c_stage1_crossfit_v1")
    p.add_argument("--promotion", type=Path, default=root / "evaluation/STAGE1_TWO_SEED_PROMOTION.json")
    p.add_argument("--gate-a", type=Path, default=root / "evaluation/step16c_stage1_low16_seed20260724_val_gate/STAGE1_VISUAL_GATE.json")
    p.add_argument("--gate-b", type=Path, default=root / "evaluation/step16c_stage1_low16_seed20260725_val_gate/STAGE1_VISUAL_GATE.json")
    p.add_argument("--dataset", type=Path, default=root / "dataset/step16c_multiscale_latents.pt")
    p.add_argument("--numeric-audit", type=Path, default=root / "audit/dataset_contract/audit_summary.json")
    p.add_argument("--support-gate", type=Path, default=root / "audit/dataset_contract/SUPPORT_VISUAL_GATE.json")
    p.add_argument("--support-montage", type=Path, default=root / "audit/dataset_contract/anatomical_support_train_only_montage.png")
    p.add_argument("--scale-summary", type=Path, default=root / "audit/decomposition_scale/scale_audit_summary.json")
    p.add_argument("--scale-metrics", type=Path, default=root / "audit/decomposition_scale/scale_audit_metrics.csv")
    p.add_argument("--scale-montage-sagittal", type=Path, default=root / "audit/decomposition_scale/scale_audit_sagittal.png")
    p.add_argument("--scale-montage-coronal", type=Path, default=root / "audit/decomposition_scale/scale_audit_coronal.png")
    p.add_argument("--scale-montage-axial", type=Path, default=root / "audit/decomposition_scale/scale_audit_axial.png")
    p.add_argument("--scale-gate", type=Path, default=root / "audit/decomposition_scale/SCALE_VISUAL_GATE.json")
    p.add_argument("--autoencoder-checkpoint", type=Path, default=REPO_ROOT / "code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt")
    p.add_argument("--autoencoder-implementation", type=Path, default=REPO_ROOT / "code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py")
    p.add_argument("--latent-path", type=Path, default=REPO_ROOT / "code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64_reencoded_latents/reencoded_latents.pt")
    p.add_argument("--ddim-steps", type=int, default=100)
    p.add_argument("--guidance-scale", type=float, default=1.5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", action="store_true", default=False)
    return p


if __name__ == "__main__":
    export(parser().parse_args())
