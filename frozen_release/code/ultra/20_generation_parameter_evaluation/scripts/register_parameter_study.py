#!/usr/bin/env python3
"""Register the train-only Step20 inference-parameter study before sampling."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from step20_common import (
    REPO_ROOT,
    SCHEMA_VERSION,
    STEP_ROOT,
    file_record,
    load_and_verify_protocol,
    load_train_payload,
    read_json,
    repo_path,
    sha256_file,
    validate_parameters,
    write_json,
)


def candidates() -> list[dict[str, object]]:
    values = [
        ("baseline", 100, 1.5, 100, 1.0),
        ("s1_steps_50", 50, 1.5, 100, 1.0),
        ("s1_steps_200", 200, 1.5, 100, 1.0),
        ("s1_guidance_1p0", 100, 1.0, 100, 1.0),
        ("s1_guidance_2p0", 100, 2.0, 100, 1.0),
        ("s2_steps_50", 100, 1.5, 50, 1.0),
        ("s2_steps_200", 100, 1.5, 200, 1.0),
        ("s2_guidance_0p5", 100, 1.5, 100, 0.5),
        ("s2_guidance_1p5", 100, 1.5, 100, 1.5),
        ("joint_guidance_low", 100, 1.0, 100, 0.5),
        ("joint_guidance_high", 100, 2.0, 100, 1.5),
        ("fast_50_50", 50, 1.5, 50, 1.0),
        ("slow_200_200", 200, 1.5, 200, 1.0),
    ]
    result = [
        {
            "candidate_id": name,
            "stage1_ddim_steps": s1_steps,
            "stage1_guidance_scale": s1_guidance,
            "stage2_ddim_steps": s2_steps,
            "stage2_guidance_scale": s2_guidance,
        }
        for name, s1_steps, s1_guidance, s2_steps, s2_guidance in values
    ]
    for item in result:
        validate_parameters(item)
    return result


def select_stratified_subjects(parent: dict, count: int) -> list[str]:
    payload, train_indices = load_train_payload(parent)
    condition = payload["conditions_64"][train_indices].float()
    lesion_voxels = condition[:, 1].sum(dim=(1, 2, 3)).numpy()
    metadata = payload["metadata"]
    ordered = sorted(range(len(train_indices)), key=lambda index: (float(lesion_voxels[index]), str(metadata[train_indices[index]]["subject_id"])))
    positions = np.linspace(0, len(ordered) - 1, count).round().astype(int).tolist()
    selected = [str(metadata[train_indices[ordered[position]]]["subject_id"]) for position in positions]
    if len(set(selected)) != count:
        raise RuntimeError("Deterministic lesion-volume stratification produced duplicate subjects.")
    return selected


def register(args: argparse.Namespace) -> None:
    if args.screen_subjects < 4 or args.screen_subjects > 16:
        raise ValueError("screen_subjects must be in [4, 16].")
    parent = load_and_verify_protocol(args.parent_protocol)
    gate = read_json(args.parent_gate)
    if gate.get("status") != "PASS" or gate.get("test_used") is not False:
        raise RuntimeError("Step16D formal gate must be a test-isolated PASS.")
    closure = read_json(args.mainline_closure)
    if closure.get("status") != "PASS_MAINLINE_CLOSED" or closure.get("test_driven_retuning_authorized") is not False:
        raise RuntimeError("Step18 mainline closure must be frozen before Step20 registration.")

    implementation_names = (
        "step20_common.py",
        "register_parameter_study.py",
        "run_parameter_study.py",
        "record_parameter_gate.py",
        "export_new_synthetic_set.py",
        "audit_new_synthetic_set.py",
        "record_new_dataset_gate.py",
    )
    implementation_paths = [STEP_ROOT / "scripts" / name for name in implementation_names]
    missing = [path for path in implementation_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Step20 implementation is incomplete: %s" % missing)

    selected_subjects = select_stratified_subjects(parent, args.screen_subjects)
    stage1_eval_seeds = [20262001, 20262002]
    stage2_eval_seeds = [20262101, 20262102]
    export_stage1_seeds = [20263001, 20263002]
    export_stage2_seeds = [20264001, 20264002]
    old_seeds = set(int(value) for value in parent["sampling"]["stage1_sample_seeds"] + parent["sampling"]["stage2_sample_seeds"])
    all_new = stage1_eval_seeds + stage2_eval_seeds + export_stage1_seeds + export_stage2_seeds
    if len(set(all_new)) != len(all_new) or old_seeds.intersection(all_new):
        raise RuntimeError("Step20 sampling seeds overlap each other or Step16D formal seeds.")

    protocol = {
        "schema_version": SCHEMA_VERSION,
        "status": "REGISTERED_BEFORE_PARAMETER_STUDY",
        "registered_utc": datetime.now(timezone.utc).isoformat(),
        "scientific_role": "post-mainline train-only inference-parameter sensitivity and independent synthetic export",
        "parent_step16d_protocol": file_record(args.parent_protocol),
        "parent_step16d_gate": file_record(args.parent_gate),
        "step18_mainline_closure": file_record(args.mainline_closure),
        "test_policy": {
            "locked_step18_test_must_not_be_read": True,
            "test_driven_retuning_authorized": False,
            "parameter_screen_sources": "fixed Step16D training conditions only",
            "claim_boundary": "parameter sensitivity and generation capability; no new downstream benefit claim",
        },
        "screen": {
            "subject_count": len(selected_subjects),
            "subject_ids": selected_subjects,
            "selection": "deterministic evenly-spaced ranks after sorting 56 train conditions by lesion volume",
            "stage1_model_variants": [0, 1],
            "stage1_sample_seeds": stage1_eval_seeds,
            "stage2_sample_seeds": stage2_eval_seeds,
            "paired_noise_between_lesion_and_null": True,
            "common_random_numbers_across_candidates": True,
            "sample_batch_size": int(args.sample_batch_size),
            "precision": "fp32",
        },
        "parameter_candidates": candidates(),
        "parameters_not_scanned": {
            "checkpoints": "frozen promoted Step16C checkpoints",
            "autoencoder": "frozen Step14D highres_c2_s64",
            "training_hyperparameters": "already locked; changing them would require a new training study",
            "sample_batch_size": "runtime parameter only, fixed by protocol",
            "precision": "fp32 fixed to preserve the validated numerical contract",
        },
        "numeric_thresholds": parent["thresholds"],
        "selection_policy": {
            "numeric_pass_required": True,
            "all_three_plane_montages_must_be_reviewed": True,
            "automatic_best_claim_forbidden": True,
            "baseline_is_default_if_no_candidate_has_a_clear_quality_advantage": True,
            "selection_must_not_use_step18_test_or_downstream_metrics": True,
        },
        "new_dataset_export": {
            "source_subjects": 56,
            "variants": 2,
            "stage1_sample_seeds": export_stage1_seeds,
            "stage2_sample_seeds": export_stage2_seeds,
            "paired_noise_between_lesion_and_null": True,
            "lesion_conditioned_images": 112,
            "lesion_null_images": 112,
            "total_images": 224,
            "lesion_annotation_semantics": "exported conditioning mask; not a model-predicted segmentation",
        },
        "registered_outputs": {
            "study_dir": repo_path(args.study_dir),
            "parameter_gate": repo_path(args.parameter_gate),
            "new_dataset_dir": repo_path(args.new_dataset_dir),
            "new_dataset_audit_dir": repo_path(args.new_dataset_audit_dir),
            "new_dataset_gate": repo_path(args.new_dataset_gate),
        },
        "implementation_hashes": {repo_path(path): sha256_file(path) for path in implementation_paths},
    }
    write_json(args.output_path, protocol, exclusive=True)
    status_path = args.output_path.with_name("PARAMETER_STUDY_REGISTERED.txt")
    write_json(status_path.with_suffix(".json"), {"status": "REGISTERED", "protocol": file_record(args.output_path)}, exclusive=True)
    status_path.write_text("REGISTERED\nPROTOCOL_SHA256=%s\n" % sha256_file(args.output_path), encoding="utf-8")
    print("[done] Step20 protocol: %s" % args.output_path, flush=True)
    print("[subjects] %s" % ",".join(selected_subjects), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Register the train-only Step20 parameter study.")
    result.add_argument("--parent-protocol", type=Path, default=REPO_ROOT / "code/ultra/16d_formal_synthetic_export/protocol/FORMAL_SYNTHESIS_PROTOCOL.json")
    result.add_argument("--parent-gate", type=Path, default=REPO_ROOT / "code/ultra/16d_formal_synthetic_export/evaluation/step16d_formal_train56_v1_gate/FORMAL_SYNTHETIC_GATE.json")
    result.add_argument("--mainline-closure", type=Path, default=REPO_ROOT / "code/ultra/18_downstream_validation/evaluation/step18_primary_step16c_final_closure/STEP18_FINAL_CLOSURE.json")
    result.add_argument("--output-path", type=Path, default=STEP_ROOT / "protocol/STEP20_PARAMETER_STUDY.json")
    result.add_argument("--study-dir", type=Path, default=STEP_ROOT / "evaluation/step20_parameter_study_v1")
    result.add_argument("--parameter-gate", type=Path, default=STEP_ROOT / "evaluation/step20_parameter_study_v1/PARAMETER_SELECTION_GATE.json")
    result.add_argument("--new-dataset-dir", type=Path, default=STEP_ROOT / "outputs/step20_new_synthetic_v1")
    result.add_argument("--new-dataset-audit-dir", type=Path, default=STEP_ROOT / "evaluation/step20_new_synthetic_v1_audit")
    result.add_argument("--new-dataset-gate", type=Path, default=STEP_ROOT / "evaluation/step20_new_synthetic_v1_audit/NEW_SYNTHETIC_SET_GATE.json")
    result.add_argument("--screen-subjects", type=int, default=8)
    result.add_argument("--sample-batch-size", type=int, default=1)
    return result


if __name__ == "__main__":
    register(parser().parse_args())
