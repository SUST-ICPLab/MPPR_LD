#!/usr/bin/env python3
"""Export one leakage-free generated-low32 OOF sample for each train subject."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

from mid32_common import CosineVSchedule, build_model, ddim_v_sample
from mid32_crossfit_common import (
    MID32_CROSSFIT_SAMPLING_SEEDS,
    MID32_CROSSFIT_STAGE,
    MID32_CROSSFIT_TARGET_UPDATES,
    MID32_CROSSFIT_TRAINING_SEEDS,
    fit_normalization,
    verify_crossfit_basis,
)
from three_scale_common import STEP19B_SCRIPTS, STEP_ROOT, repo_path

if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))

from common import atomic_torch_save, downsample_blocks, sha256_file, torch_load_compatible, upsample_blocks, write_json  # noqa: E402
from crossfit_common import CROSSFIT_FOLDS, fold_indices, subject_ids  # noqa: E402


DDIM_STEPS = 100
GUIDANCE_SCALE = 1.0
STATUS = "MID32_OOF_EXPORT_REQUIRES_INDEPENDENT_AUDIT"
HERE = Path(__file__).resolve().parent


def sample_batches(model, schedule, low16, condition32, noise, mean, std, rms, device, batch_size):
    results: List[torch.Tensor] = []
    for start in range(0, len(low16), batch_size):
        stop = min(start + batch_size, len(low16))
        normalized_low = (low16[start:stop].to(device).float() - mean) / std
        normalized_residual = ddim_v_sample(
            model, schedule, normalized_low, condition32[start:stop].to(device).float(),
            noise[start:stop].to(device), DDIM_STEPS, GUIDANCE_SCALE,
        )
        results.append((normalized_residual * rms).cpu())
    return torch.cat(results).contiguous()


def training_hashes() -> Dict[str, str]:
    return {
        "mid32_common_sha256": sha256_file(HERE / "mid32_common.py"),
        "mid32_crossfit_common_sha256": sha256_file(HERE / "mid32_crossfit_common.py"),
        "base_trainer_sha256": sha256_file(HERE / "train_mid32_formal.py"),
        "crossfit_trainer_sha256": sha256_file(HERE / "train_mid32_crossfit.py"),
    }


def verify_fold(args, verified, fold, checkpoint_path, summary_path):
    state = torch_load_compatible(checkpoint_path, args.device)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    contract = state.get("run_contract") or {}
    fit, heldout = fold_indices(verified["payload"], fold)
    updates_per_epoch = int(contract.get("training", {}).get("optimizer_updates_per_complete_epoch", -1))
    expected_epochs = MID32_CROSSFIT_TARGET_UPDATES // updates_per_epoch if updates_per_epoch > 0 else -1
    required_summary = {
        "status": "MID32_CROSSFIT_FOLD_COMPLETE_REQUIRES_OOF_EXPORT_AUDIT",
        "fold": fold, "completed_optimizer_updates": MID32_CROSSFIT_TARGET_UPDATES,
        "completed_epochs": expected_epochs, "heldout_used_for_training": False,
        "heldout_used_for_checkpoint_selection": False, "official_validation_used": False, "test_used": False,
    }
    if any(summary.get(key) != value for key, value in required_summary.items()):
        raise RuntimeError("Fold %d training summary is incomplete or stale." % fold)
    if summary.get("checkpoint_sha256") != sha256_file(checkpoint_path):
        raise RuntimeError("Fold %d checkpoint differs from its summary." % fold)
    if state.get("stage") != MID32_CROSSFIT_STAGE or int(state.get("fold", -1)) != fold:
        raise RuntimeError("Wrong checkpoint identity for fold %d." % fold)
    if int(state.get("completed_optimizer_updates", -1)) != MID32_CROSSFIT_TARGET_UPDATES or state.get("test_used") is not False:
        raise RuntimeError("Fold %d did not complete the test-isolated budget." % fold)
    if contract.get("formal") is not True or contract.get("input_hashes") != verified["hashes"] or contract.get("basis_hashes") != verified["basis_hashes"]:
        raise RuntimeError("Fold %d evidence chain changed." % fold)
    if contract.get("implementation_hashes") != training_hashes():
        raise RuntimeError("Fold %d implementation changed." % fold)
    if int(contract.get("training", {}).get("seed", -1)) != MID32_CROSSFIT_TRAINING_SEEDS[fold]:
        raise RuntimeError("Fold %d training seed changed." % fold)
    crossfit = contract.get("crossfit") or {}
    metadata = verified["payload"]["metadata"]
    if crossfit.get("fit_subjects") != subject_ids(metadata, fit) or crossfit.get("heldout_subjects") != subject_ids(metadata, heldout):
        raise RuntimeError("Fold %d fit/heldout identities changed." % fold)
    if any(crossfit.get(key) is not False for key in ("heldout_used_for_training", "heldout_used_for_checkpoint_selection", "official_validation_used")):
        raise RuntimeError("Fold %d does not prove leakage-free training." % fold)
    mean, std, rms = fit_normalization(verified["payload"], fit)
    stored = contract.get("normalization") or {}
    observed = (
        torch.tensor(stored.get("low16_mean", [])).view_as(mean),
        torch.tensor(stored.get("low16_std", [])).view_as(std),
        torch.tensor(stored.get("mid_residual32_rms", [])).view_as(rms),
    )
    if not all(torch.equal(left, right) for left, right in zip((mean, std, rms), observed)):
        raise RuntimeError("Fold %d normalization is not fit-only." % fold)
    return state, contract, fit, heldout, mean, std, rms


def export(args: argparse.Namespace) -> None:
    if args.ddim_steps != DDIM_STEPS or args.guidance_scale != GUIDANCE_SCALE or args.amp:
        raise ValueError("Formal Mid32 OOF export is frozen to DDIM100, CFG1.0 and FP32.")
    if args.sample_batch_size < 1:
        raise ValueError("sample_batch_size must be positive.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("OOF output directory is non-empty: %s" % args.output_dir)
    verified = verify_crossfit_basis(
        args.dataset, args.build_summary, args.dataset_audit, args.smoke_audit,
        args.formal_input_audit, args.visual_fail_gate,
    )
    payload = verified["payload"]
    train_indices = verified["train_indices"]
    source_oof = {index: verified["oof_low"][position].float() for position, index in enumerate(train_indices)}
    device = torch.device(args.device)
    by_source: Dict[int, Dict[str, Any]] = {}
    checkpoints: List[Dict[str, Any]] = []

    for fold in range(CROSSFIT_FOLDS):
        run_dir = args.checkpoint_root / args.run_template.format(fold=fold)
        checkpoint_path = run_dir / "checkpoints/final.pt"
        summary_path = run_dir / "training_summary.json"
        state, contract, fit, heldout, mean, std, rms = verify_fold(args, verified, fold, checkpoint_path, summary_path)
        model = build_model(state["model_config"]).to(device)
        model.load_state_dict(state["ema_model_state"], strict=True)
        model.eval().requires_grad_(False)
        diffusion = contract["diffusion"]
        schedule = CosineVSchedule(int(diffusion["timesteps"]), device, float(diffusion["cosine_offset"]))
        raw_low = torch.stack([source_oof[index] for index in heldout]).contiguous()
        condition = payload["conditions_32"][heldout].float().contiguous()
        null_condition = condition.clone()
        null_condition[:, 0:2] = 0
        generator = torch.Generator(device="cpu").manual_seed(MID32_CROSSFIT_SAMPLING_SEEDS[fold])
        noise = torch.randn((len(heldout), 2, 32, 32, 32), generator=generator, dtype=torch.float32)
        print("[OOF fold %d] subjects=%d seed=%d" % (fold, len(heldout), MID32_CROSSFIT_SAMPLING_SEEDS[fold]), flush=True)
        residual = sample_batches(model, schedule, raw_low, condition, noise, mean.to(device), std.to(device), rms.to(device), device, args.sample_batch_size)
        null_residual = sample_batches(model, schedule, raw_low, null_condition, noise, mean.to(device), std.to(device), rms.to(device), device, args.sample_batch_size)
        generated_low32 = upsample_blocks(raw_low, 2) + residual
        null_low32 = upsample_blocks(raw_low, 2) + null_residual
        checkpoint_sha = sha256_file(checkpoint_path)
        checkpoints.append({
            "fold": fold, "checkpoint": repo_path(checkpoint_path), "checkpoint_sha256": checkpoint_sha,
            "training_summary": repo_path(summary_path), "training_summary_sha256": sha256_file(summary_path),
            "training_seed": MID32_CROSSFIT_TRAINING_SEEDS[fold], "sampling_seed": MID32_CROSSFIT_SAMPLING_SEEDS[fold],
            "fit_count": len(fit), "heldout_count": len(heldout),
        })
        for position, source_index in enumerate(heldout):
            if source_index in by_source:
                raise RuntimeError("Subject received more than one Mid32 OOF prediction.")
            by_source[source_index] = {
                "source_low": raw_low[position], "residual": residual[position], "low32": generated_low32[position],
                "residual_normalized": residual[position] / rms.cpu()[0],
                "null_residual": null_residual[position], "null_low32": null_low32[position],
                "null_residual_normalized": null_residual[position] / rms.cpu()[0],
                "mean": mean.cpu()[0, :, 0, 0, 0], "std": std.cpu()[0, :, 0, 0, 0], "rms": rms.cpu()[0, :, 0, 0, 0],
                "fold": fold, "sampling_seed": MID32_CROSSFIT_SAMPLING_SEEDS[fold],
                "checkpoint": repo_path(checkpoint_path), "checkpoint_sha256": checkpoint_sha,
                "fit_subjects": subject_ids(payload["metadata"], fit),
            }
        del model, state
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if set(by_source) != set(train_indices):
        raise RuntimeError("Mid32 OOF export does not cover exactly all 56 training subjects.")
    rows = []
    for output_index, source_index in enumerate(train_indices):
        item = by_source[source_index]
        rows.append({
            "output_index": output_index, "source_index": source_index,
            "subject_id": str(payload["metadata"][source_index]["subject_id"]), "split": "train",
            "oof_fold": item["fold"], "sampling_seed": item["sampling_seed"],
            "checkpoint": item["checkpoint"], "checkpoint_sha256": item["checkpoint_sha256"],
            "fit_subjects": item["fit_subjects"],
        })
    stack = lambda key: torch.stack([by_source[index][key] for index in train_indices]).contiguous()
    source_low, residual, low32 = stack("source_low"), stack("residual"), stack("low32")
    null_residual, null_low32 = stack("null_residual"), stack("null_low32")
    q2_max = max(float(downsample_blocks(residual, 2).abs().max()), float(downsample_blocks(null_residual, 2).abs().max()))
    preservation_max = max(
        float((downsample_blocks(low32, 2) - source_low).abs().max()),
        float((downsample_blocks(null_low32, 2) - source_low).abs().max()),
    )
    if q2_max >= 1e-5 or preservation_max >= 2e-5:
        raise RuntimeError("Mid32 OOF violated Q2/low16 preservation.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "mid32_train_oof_low32.pt"
    implementation_hashes = {**training_hashes(), "export_oof_sha256": sha256_file(Path(__file__).resolve())}
    atomic_torch_save({
        "stage": MID32_CROSSFIT_STAGE, "status": STATUS,
        "source_oof_low16": source_low,
        "generated_mid_residual32_normalized": stack("residual_normalized"),
        "generated_mid_residual32": residual, "generated_low32": low32,
        "lesion_null_mid_residual32_normalized": stack("null_residual_normalized"),
        "lesion_null_mid_residual32": null_residual, "lesion_null_low32": null_low32,
        "fold_low16_mean": stack("mean"), "fold_low16_std": stack("std"),
        "fold_mid_residual32_rms": stack("rms"),
        "conditions_32": payload["conditions_32"][train_indices].float(),
        "metadata": rows, "checkpoints": checkpoints,
        "ddim_steps": DDIM_STEPS, "guidance_scale": GUIDANCE_SCALE,
        "sampler": "deterministic_projected_ddim_v_eta0", "precision": "fp32",
        "q2_constraint_max_abs": q2_max, "low16_preservation_max_abs": preservation_max,
        "input_hashes": verified["hashes"], "basis_hashes": verified["basis_hashes"],
        "implementation_hashes": implementation_hashes,
        "random_generated_to_real_paired_error_is_valid": False,
        "official_validation_used": False, "test_access_authorized": False, "test_used": False,
    }, output_path)
    write_json(args.output_dir / "oof_export_summary.json", {
        "status": STATUS, "subject_count": len(rows),
        "fold_counts": [sum(row["oof_fold"] == fold for row in rows) for fold in range(CROSSFIT_FOLDS)],
        "ddim_steps": DDIM_STEPS, "guidance_scale": GUIDANCE_SCALE, "precision": "fp32",
        "payload": repo_path(output_path), "payload_sha256": sha256_file(output_path),
        "q2_constraint_max_abs": q2_max, "low16_preservation_max_abs": preservation_max,
        "checkpoints": checkpoints, "official_validation_used": False, "test_used": False,
        "warning": "Generated-low32 OOF samples are stochastic conditions, not paired predictions of each real MRI.",
    })
    print("[done] 56 train-only Mid32 OOF low32 -> %s" % output_path, flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Export 56 leakage-free Mid32 generated-low32 OOF samples.")
    result.add_argument("--checkpoint-root", type=Path, default=STEP_ROOT / "outputs")
    result.add_argument("--run-template", default="step19c_mid32_crossfit_fold{fold}")
    result.add_argument("--output-dir", type=Path, default=STEP_ROOT / "oof/step19c_mid32_crossfit_v1")
    result.add_argument("--dataset", type=Path, default=STEP_ROOT / "dataset/step19c_three_scale_latents.pt")
    result.add_argument("--build-summary", type=Path, default=STEP_ROOT / "dataset/build_summary.json")
    result.add_argument("--dataset-audit", type=Path, default=STEP_ROOT / "audit/dataset_contract/audit_summary.json")
    result.add_argument("--smoke-audit", type=Path, default=STEP_ROOT / "audit/mid32_smoke/audit_summary.json")
    result.add_argument("--formal-input-audit", type=Path, default=STEP_ROOT / "audit/mid32_formal_inputs/audit_summary.json")
    result.add_argument("--visual-fail-gate", type=Path, default=STEP_ROOT / "evaluation/step19c_mid32_q2_seed20260734_val_gate/MID32_VISUAL_GATE.json")
    result.add_argument("--ddim-steps", type=int, default=DDIM_STEPS)
    result.add_argument("--guidance-scale", type=float, default=GUIDANCE_SCALE)
    result.add_argument("--sample-batch-size", type=int, default=1)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    result.add_argument("--amp", action="store_true", default=False)
    return result


if __name__ == "__main__":
    export(parser().parse_args())
