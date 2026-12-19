#!/usr/bin/env python3
"""Apply frozen Step19E to the frozen generated-low32 validation draws."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
STEP_ROOT = HERE.parent
STEP19C_ROOT = STEP_ROOT.parent / "19c_three_scale_anatomy_generation"
STEP19D_ROOT = STEP_ROOT.parent / "19d_deterministic_paired_high_frequency_refiner"
STEP19B_SCRIPTS = STEP_ROOT.parent / "19b_external_anatomy_generation/scripts"
for path in (HERE, STEP19D_ROOT / "scripts", STEP19B_SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from sample_edge_validation import load_json, verify_checkpoint  # noqa: E402
from refiner_common import (  # noqa: E402
    build_model,
    high64_scale,
    low32_normalization,
    project_q2,
    repo_path,
    verify_inputs,
)
from common import atomic_torch_save, sha256_file, torch_load_compatible, write_json  # noqa: E402


STATUS = "STEP19E_GENERATED_LOW32_VALIDATION_SAMPLES_REQUIRE_FULL_CHAIN_AUDIT"
FULL_STATUS = "HIGH64_FULL_VALIDATION_SAMPLES_REQUIRE_NUMERIC_AND_VISUAL_AUDIT"


def verify_edge_gate(args: argparse.Namespace) -> dict:
    gate = load_json(args.edge_gate)
    required = {
        "gate": "step19e_decoded_edge_guided_oracle_non_degradation_visual",
        "status": "PASS",
        "manual_decision": True,
        "oracle_high64_refiner_promoted": True,
        "full_chain_quality_claim_authorized": False,
        "generated_low32_validation_authorized": True,
        "second_seed_authorized": False,
        "test_access_authorized": False,
        "test_used": False,
    }
    if any(gate.get(key) != value for key, value in required.items()):
        raise RuntimeError("Step19E oracle gate does not authorize generated-low32 validation")
    audit_path = (Path(__file__).resolve().parents[4] / str(gate.get("audit_summary", ""))).resolve()
    if not audit_path.is_file() or gate.get("audit_summary_sha256") != sha256_file(audit_path):
        raise RuntimeError("Step19E oracle gate/audit binding changed")
    return gate


def verify_generated_low32(args: argparse.Namespace, payload: dict, val_indices: list[int]):
    summary = load_json(args.full_sampling_summary)
    old_gate = load_json(args.full_visual_gate)
    sample_hash = sha256_file(args.full_sample_payload)
    if summary.get("status") != FULL_STATUS or summary.get("sample_payload_sha256") != sample_hash:
        raise RuntimeError("Frozen Step19C full-chain sampling receipt changed")
    if summary.get("test_used") is not False or summary.get("subject_count") != 10:
        raise RuntimeError("Frozen Step19C validation/test contract changed")
    required_old_gate = {
        "gate": "step19c_high64_full_validation_visual",
        "status": "FAIL",
        "manual_decision": True,
        "sample_payload_sha256": sample_hash,
        "quality_claim_authorized": False,
        "test_access_authorized": False,
        "test_used": False,
    }
    if any(old_gate.get(key) != value for key, value in required_old_gate.items()):
        raise RuntimeError("Frozen Step19C full-chain FAIL gate changed")

    samples = torch_load_compatible(args.full_sample_payload, "cpu")
    required_payload = {
        "status": FULL_STATUS,
        "selected_mid32_replicates": [0, 2],
        "official_validation_used": True,
        "test_access_authorized": False,
        "test_used": False,
        "random_generated_to_real_paired_error_is_valid": False,
    }
    if any(samples.get(key) != value for key, value in required_payload.items()):
        raise RuntimeError("Frozen generated-low32 payload contract changed")
    low32 = samples.get("generated_low32")
    conditions = samples.get("conditions_64")
    if tuple(low32.shape) != (10, 2, 2, 32, 32, 32):
        raise RuntimeError("generated_low32 shape changed: %r" % (tuple(low32.shape),))
    if tuple(conditions.shape) != (10, 3, 64, 64, 64):
        raise RuntimeError("generated-low32 condition shape changed")
    if not torch.isfinite(low32).all() or not torch.isfinite(conditions).all():
        raise RuntimeError("generated-low32 inputs contain NaN/Inf")
    subjects = [str(payload["metadata"][index]["subject_id"]) for index in val_indices]
    observed = [str(row.get("subject_id")) for row in samples.get("metadata", [])]
    if observed != subjects:
        raise RuntimeError("generated-low32 subjects differ from the frozen validation split")
    return low32.float().contiguous(), conditions.float().contiguous(), subjects, samples


@torch.inference_mode()
def sample(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Step19E generated validation output is non-empty: %s" % args.output_dir)
    if args.batch_size < 1:
        raise ValueError("batch_size must be positive")
    verify_edge_gate(args)
    verified = verify_inputs(
        args.dataset,
        args.build_summary,
        args.dataset_audit,
        args.diagnosis_gate,
        args.baseline_gate,
        args.baseline_samples,
    )
    checkpoint, _, contract = verify_checkpoint(args, verified["evidence_hashes"])
    payload = verified["payload"]
    val_indices = verified["val_indices"]
    low32, conditions, subjects, source_samples = verify_generated_low32(args, payload, val_indices)

    device = torch.device(args.device)
    mean, std = low32_normalization(payload, device)
    residual_scale = high64_scale(payload, device)
    model = build_model(checkpoint["model_config"], use_checkpoint=False).to(device)
    model.load_state_dict(checkpoint["ema_model_state"], strict=True)
    model.eval().requires_grad_(False)

    flat_low = low32.flatten(0, 1)
    flat_condition = conditions[:, None].expand(-1, 2, -1, -1, -1, -1).flatten(0, 1)
    outputs = []
    for start in range(0, flat_low.shape[0], args.batch_size):
        stop = min(start + args.batch_size, flat_low.shape[0])
        predicted = model((flat_low[start:stop].to(device) - mean) / std, flat_condition[start:stop].to(device))
        outputs.append((project_q2(predicted) * residual_scale).cpu())
    residual = torch.cat(outputs).reshape(10, 2, 2, 64, 64, 64).contiguous()
    if not torch.isfinite(residual).all():
        raise RuntimeError("Step19E generated-low32 inference produced NaN/Inf")
    q2_max = float(torch.nn.functional.avg_pool3d(residual.flatten(0, 1), 2, 2).abs().max())
    if q2_max >= 1e-5:
        raise RuntimeError("Step19E generated-low32 output left Q2: %.8g" % q2_max)

    metadata = [
        {
            "output_index": position,
            "source_index": int(val_indices[position]),
            "subject_id": subjects[position],
            "split": "val",
            "replicate_count": 2,
        }
        for position in range(10)
    ]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    output_path = args.output_dir / "step19e_generated_low32_validation.pt"
    atomic_torch_save(
        {
            "status": STATUS,
            "stage": contract["stage"],
            "generated_low32": low32,
            "predicted_high_residual64": residual,
            "conditions_64": conditions,
            "metadata": metadata,
            "selected_mid32_replicates": source_samples["selected_mid32_replicates"],
            "training_seed": int(contract["seed"]),
            "checkpoint": repo_path(args.checkpoint),
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "edge_gate_sha256": sha256_file(args.edge_gate),
            "source_full_sample_payload_sha256": sha256_file(args.full_sample_payload),
            "source_full_visual_gate_sha256": sha256_file(args.full_visual_gate),
            "deterministic_given_low32": True,
            "new_randomness_introduced": False,
            "sample_seed": None,
            "q2_constraint_max_abs": q2_max,
            "random_generated_to_real_paired_error_is_valid": False,
            "quality_claim_authorized": False,
            "test_access_authorized": False,
            "test_used": False,
            "implementation_sha256": sha256_file(Path(__file__).resolve()),
        },
        output_path,
    )
    write_json(
        args.output_dir / "sampling_summary.json",
        {
            "status": STATUS,
            "subjects": subjects,
            "subject_count": len(subjects),
            "replicates_per_subject": 2,
            "sample_count": 20,
            "deterministic_given_low32": True,
            "new_randomness_introduced": False,
            "sample_seed": None,
            "sample_payload": repo_path(output_path),
            "sample_payload_sha256": sha256_file(output_path),
            "q2_constraint_max_abs": q2_max,
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "edge_gate_sha256": sha256_file(args.edge_gate),
            "source_full_sample_payload_sha256": sha256_file(args.full_sample_payload),
            "random_generated_to_real_paired_error_is_valid": False,
            "quality_claim_authorized": False,
            "next_step": "full_chain_numeric_and_three_view_audit_against_step16c_and_step19e_oracle",
            "test_access_authorized": False,
            "test_used": False,
        },
    )
    print("[done] Step19E generated-low32 validation -> %s" % output_path, flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--dataset", type=Path, default=STEP19C_ROOT / "dataset/step19c_three_scale_latents.pt")
    result.add_argument("--build-summary", type=Path, default=STEP19C_ROOT / "dataset/build_summary.json")
    result.add_argument("--dataset-audit", type=Path, default=STEP19C_ROOT / "audit/dataset_contract/audit_summary.json")
    result.add_argument("--diagnosis-gate", type=Path, default=STEP19C_ROOT / "evaluation/step19c_high64_oracle_diagnostic/HIGH64_ORACLE_VISUAL_DIAGNOSIS.json")
    result.add_argument("--baseline-gate", type=Path, default=STEP19C_ROOT.parent / "16c_multiscale_latent_diffusion/evaluation/step16c_stage2_qres64_bc40_seed20260727_val_gate/STAGE2_VISUAL_GATE.json")
    result.add_argument("--baseline-samples", type=Path, default=STEP19C_ROOT.parent / "16c_multiscale_latent_diffusion/samples/step16c_stage2_qres64_bc40_seed20260727_val_ddim100_g1p0/stage2_validation_samples.pt")
    result.add_argument("--step19d-gate", type=Path, required=True)
    result.add_argument("--autoencoder", type=Path, default=STEP19C_ROOT.parent / "19b_external_anatomy_generation/integration/step19b_bonbid_autoencoder.pt")
    result.add_argument("--checkpoint", type=Path, required=True)
    result.add_argument("--run-contract", type=Path, required=True)
    result.add_argument("--training-summary", type=Path, required=True)
    result.add_argument("--edge-gate", type=Path, required=True)
    result.add_argument("--full-sample-payload", type=Path, default=STEP19C_ROOT / "samples/step19c_high64_two_seed_full_val_ddim100_g1p0/high64_full_validation_samples.pt")
    result.add_argument("--full-sampling-summary", type=Path, default=STEP19C_ROOT / "samples/step19c_high64_two_seed_full_val_ddim100_g1p0/sampling_summary.json")
    result.add_argument("--full-visual-gate", type=Path, default=STEP19C_ROOT / "evaluation/step19c_high64_two_seed_full_val_gate/HIGH64_FULL_VISUAL_GATE.json")
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--batch-size", type=int, default=1)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


if __name__ == "__main__":
    sample(parser().parse_args())
