#!/usr/bin/env python3
"""Decode Step19E validation output and enforce Step19D/Step16C floors."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
STEP_ROOT = HERE.parent
STEP19D_ROOT = STEP_ROOT.parent / "19d_deterministic_paired_high_frequency_refiner"
STEP19D_SCRIPTS = STEP19D_ROOT / "scripts"
STEP19C_ROOT = STEP_ROOT.parent / "19c_three_scale_anatomy_generation"
STEP19C_SCRIPTS = STEP19C_ROOT / "scripts"
STEP19B_SCRIPTS = STEP_ROOT.parent / "19b_external_anatomy_generation/scripts"
for path in (HERE, STEP19D_SCRIPTS, STEP19C_SCRIPTS, STEP19B_SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from sample_edge_validation import STATUS as SAMPLE_STATUS  # noqa: E402
from audit_oracle_validation import add_row, summarize  # noqa: E402
from audit_stage1_low16 import decode_parent_normalized, gray_panel, load_autoencoder  # noqa: E402
from audit_stage2_validation import stage2_condition_panel, stage2_spatial_center  # noqa: E402
from audit_mid32_validation import compose_montage  # noqa: E402
from common import sha256_file, torch_load_compatible, upsample_blocks, write_csv, write_json  # noqa: E402
from three_scale_common import load_json, repo_path  # noqa: E402

PASS_STATUS = "NUMERIC_PASS_REQUIRES_STEP16C_NONDEGRADATION_VISUAL_REVIEW"
FAIL_STATUS = "NUMERIC_FAIL_RETAIN_STEP16C_BASELINE"


def verify_step19e(args):
    summary = load_json(args.sampling_summary)
    if summary.get("status") != SAMPLE_STATUS or summary.get("sample_payload_sha256") != sha256_file(args.sample_payload):
        raise RuntimeError("Step19E sample receipt is stale.")
    if summary.get("deterministic_output") is not True or summary.get("test_used") is not False:
        raise RuntimeError("Step19E deterministic/test contract changed.")
    sample = torch_load_compatible(args.sample_payload, "cpu")
    required = {"status": SAMPLE_STATUS, "deterministic_output": True, "sample_seed": None,
                "paired_error_is_valid": True, "test_access_authorized": False, "test_used": False}
    if any(sample.get(key) != value for key, value in required.items()):
        raise RuntimeError("Step19E sample payload contract changed.")
    if sample.get("implementation_sha256") != sha256_file(Path(__file__).with_name("sample_edge_validation.py")):
        raise RuntimeError("Step19E sampler changed after generation.")
    return sample


def verify_step19d(args):
    gate = load_json(args.step19d_gate)
    audit = load_json(args.step19d_audit_summary)
    if gate.get("status") != "FAIL" or gate.get("numeric_status") != FAIL_STATUS or gate.get("test_used") is not False:
        raise RuntimeError("Frozen Step19D FAIL gate changed.")
    if gate.get("audit_summary_sha256") != sha256_file(args.step19d_audit_summary):
        raise RuntimeError("Step19D gate/audit binding changed.")
    if audit.get("sample_payload_sha256") != sha256_file(args.step19d_sample):
        raise RuntimeError("Step19D audit/sample binding changed.")
    sample = torch_load_compatible(args.step19d_sample, "cpu")
    if sample.get("test_used") is not False or sample.get("deterministic_output") is not True:
        raise RuntimeError("Step19D sample contract changed.")
    return sample


@torch.inference_mode()
def audit(args):
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Step19E audit output is non-empty: %s" % args.output_dir)
    sample = verify_step19e(args)
    step19d = verify_step19d(args)
    payload = torch_load_compatible(args.dataset, "cpu")
    metadata = sample["metadata"]
    subjects = [str(row["subject_id"]) for row in metadata]
    if len(subjects) != 10 or metadata != step19d.get("metadata"):
        raise RuntimeError("Step19E/Step19D validation identity differs.")
    true_low = sample["true_low32"].float(); predicted = sample["predicted_high_residual64"].float()
    target = sample["target_high_residual64"].float(); condition64 = sample["conditions_64"].float()
    predicted19d = step19d["predicted_high_residual64"].float()
    if tuple(predicted.shape) != (10,2,64,64,64) or not all(torch.isfinite(v).all() for v in (true_low,predicted,target,condition64,predicted19d)):
        raise RuntimeError("Step19E tensor shape/finite check failed.")
    q2_max = float(F.avg_pool3d(predicted,2,2).abs().max())
    latent19e = float((predicted-target).abs().mean()); latent19d = float((predicted19d-target).abs().mean()); latent_zero = float(target.abs().mean())
    rms_ratio = float(predicted.square().mean().sqrt()/target.square().mean().sqrt().clamp_min(1e-8))
    per_case19e = (predicted-target).abs().flatten(1).mean(1); per_case19d = (predicted19d-target).abs().flatten(1).mean(1)

    device = torch.device(args.device)
    parent = payload["normalization"]["parent"]
    mean = torch.as_tensor(parent["channel_mean"],device=device).view(1,2,1,1,1)
    std = torch.as_tensor(parent["channel_std"],device=device).view(1,2,1,1,1)
    ae = load_autoencoder(args.autoencoder,device)
    volumes = {key:[] for key in ("real_ae","low32_only","step19d","step19e")}
    for i in range(10):
        base=upsample_blocks(true_low[i:i+1],2)
        for key,residual in (("real_ae",target),("step19d",predicted19d),("step19e",predicted)):
            volumes[key].append(decode_parent_normalized(ae,base+residual[i:i+1],mean,std,device))
        volumes["low32_only"].append(decode_parent_normalized(ae,base,mean,std,device))
    del ae; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    baseline_gate=load_json(args.baseline_gate)
    if baseline_gate.get("status")!="PASS" or baseline_gate.get("training_seed")!=20260727 or baseline_gate.get("sample_payload_sha256")!=sha256_file(args.baseline_samples):
        raise RuntimeError("Frozen Step16C baseline changed.")
    baseline=torch_load_compatible(args.baseline_samples,"cpu")
    if baseline.get("test_used") is not False or [str(r["subject_id"]) for r in baseline["metadata"]] != subjects:
        raise RuntimeError("Step16C validation identity/test contract changed.")
    baseline_dataset=torch_load_compatible(args.baseline_dataset,"cpu"); bp=baseline_dataset["normalization"]["parent"]
    bm=torch.as_tensor(bp["channel_mean"],device=device).view(1,2,1,1,1); bs=torch.as_tensor(bp["channel_std"],device=device).view(1,2,1,1,1)
    bae=load_autoencoder(args.baseline_autoencoder,device); baseline_volumes=[]
    for i in range(10):
        current=[]
        for v in range(2):
            parent=upsample_blocks(baseline["e2e_generated_low"][i:i+1,v],4)+baseline["e2e_generated_residual"][i:i+1,v]
            current.append(decode_parent_normalized(bae,parent,bm,bs,device))
        baseline_volumes.append(current)
    del bae; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    args.output_dir.mkdir(parents=True,exist_ok=False); panel_dir=args.output_dir/"per_subject"; panel_dir.mkdir(); rows=[]
    for i,subject in enumerate(subjects):
        real=volumes["real_ae"][i]
        add_row(rows,subject,"real_ae",real,condition64[i])
        add_row(rows,subject,"low32_only",volumes["low32_only"][i],condition64[i],real)
        add_row(rows,subject,"step19d",volumes["step19d"][i],condition64[i],real)
        add_row(rows,subject,"step19e",volumes["step19e"][i],condition64[i],real)
        add_row(rows,subject,"step16c_e2e",baseline_volumes[i][0],condition64[i],variant="v0")
        add_row(rows,subject,"step16c_e2e",baseline_volumes[i][1],condition64[i],variant="v1")
        center=stage2_spatial_center(condition64[i]); display=[real,volumes["low32_only"][i],volumes["step19d"][i],volumes["step19e"][i],baseline_volumes[i][0],baseline_volumes[i][1]]
        labels=["real-AE-transfer","true-low32-only","Step19D","Step19E","Step16C-e2e-v0","Step16C-e2e-v1"]
        for axis,view in enumerate(("sagittal","coronal","axial")):
            panels=[stage2_condition_panel(condition64[i],axis,center[axis],"%s condition"%subject)]
            panels.extend(gray_panel(value,axis,center[axis],label) for value,label in zip(display,labels))
            compose_montage(panel_dir/("subject_%s_%s.png"%(subject,view)),[panels])
    groups=summarize(rows)
    checks={
        "all_finite":True,
        "q2_constraint":q2_max<1e-5,
        "latent_mae_beats_step19d":latent19e<latent19d,
        "latent_mae_beats_zero_residual":latent19e<latent_zero,
        "noncollapsed_residual_rms":0.10<=rms_ratio<=1.50,
        "per_case_latent_mae_no_major_regression":bool(torch.all(per_case19e<=per_case19d*1.10)),
        "decoded_paired_mae_beats_low32_only":groups["step19e"]["paired_mri_mae_median"]<groups["low32_only"]["paired_mri_mae_median"],
        "decoded_paired_mae_not_worse_than_step19d":groups["step19e"]["paired_mri_mae_median"]<=groups["step19d"]["paired_mri_mae_median"],
        "gradient_distance_to_real_not_worse_than_step16c":abs(groups["step19e"]["gradient_energy_median"]-groups["real_ae"]["gradient_energy_median"])<=abs(groups["step16c_e2e"]["gradient_energy_median"]-groups["real_ae"]["gradient_energy_median"]),
        "gradient_distance_to_real_better_than_step19d":abs(groups["step19e"]["gradient_energy_median"]-groups["real_ae"]["gradient_energy_median"])<abs(groups["step19d"]["gradient_energy_median"]-groups["real_ae"]["gradient_energy_median"]),
        "support_mae_not_worse_than_step16c":groups["step19e"]["support_mae_median"]<=groups["step16c_e2e"]["support_mae_median"],
        "support_dice_not_worse_than_step16c":groups["step19e"]["support_soft_dice_median"]>=groups["step16c_e2e"]["support_soft_dice_median"],
    }
    flags=[k for k,v in checks.items() if not v]; status=PASS_STATUS if not flags else FAIL_STATUS
    write_csv(args.output_dir/"step19e_non_degradation_metrics.csv",rows)
    panel_hashes={repo_path(p):sha256_file(p) for p in sorted(panel_dir.glob("*.png"))}
    write_json(args.output_dir/"step19e_oracle_audit_summary.json",{
        "status":status,"flags":flags,"checks":checks,"split":"validation_only","subjects":subjects,"groups":groups,
        "latent":{"step19e_mae":latent19e,"step19d_mae":latent19d,"zero_residual_mae":latent_zero,"step19e_rms_ratio":rms_ratio,"q2_constraint_max_abs":q2_max,"per_case_mae_ratio_max":float((per_case19e/per_case19d.clamp_min(1e-8)).max())},
        "sample_payload":repo_path(args.sample_payload),"sample_payload_sha256":sha256_file(args.sample_payload),
        "step19d_sample_sha256":sha256_file(args.step19d_sample),"step19d_gate_sha256":sha256_file(args.step19d_gate),
        "step16c_baseline_sample_sha256":sha256_file(args.baseline_samples),"panel_count":len(panel_hashes),"panel_sha256":panel_hashes,
        "quality_claim_authorized":False,"manual_three_view_review_required":True,"next_step":"record_step19e_visual_gate" if not flags else "retain_step16c_and_close_or_redesign_step19e","test_access_authorized":False,"test_used":False,"implementation_sha256":sha256_file(Path(__file__).resolve())})
    print("[%s] flags=%r panels=%d"%(status,flags,len(panel_hashes)),flush=True)


def parser():
    p=argparse.ArgumentParser(); p.add_argument("--dataset",type=Path,default=STEP19C_ROOT/"dataset/step19c_three_scale_latents.pt"); p.add_argument("--sample-payload",type=Path,required=True); p.add_argument("--sampling-summary",type=Path,required=True); p.add_argument("--step19d-sample",type=Path,default=STEP19D_ROOT/"samples/step19d_oracle_bc24_fp32_seed20260738_val/step19d_oracle_validation.pt"); p.add_argument("--step19d-audit-summary",type=Path,default=STEP19D_ROOT/"evaluation/step19d_oracle_bc24_fp32_seed20260738_val_gate/step19d_oracle_audit_summary.json"); p.add_argument("--step19d-gate",type=Path,default=STEP19D_ROOT/"evaluation/step19d_oracle_bc24_fp32_seed20260738_val_gate/ORACLE_VISUAL_GATE.json"); p.add_argument("--autoencoder",type=Path,default=STEP_ROOT.parent/"19b_external_anatomy_generation/integration/step19b_bonbid_autoencoder.pt"); p.add_argument("--baseline-gate",type=Path,default=STEP_ROOT.parent/"16c_multiscale_latent_diffusion/evaluation/step16c_stage2_qres64_bc40_seed20260727_val_gate/STAGE2_VISUAL_GATE.json"); p.add_argument("--baseline-samples",type=Path,default=STEP_ROOT.parent/"16c_multiscale_latent_diffusion/samples/step16c_stage2_qres64_bc40_seed20260727_val_ddim100_g1p0/stage2_validation_samples.pt"); p.add_argument("--baseline-dataset",type=Path,default=STEP_ROOT.parent/"16c_multiscale_latent_diffusion/dataset/step16c_multiscale_latents.pt"); p.add_argument("--baseline-autoencoder",type=Path,default=STEP_ROOT.parent/"14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt"); p.add_argument("--output-dir",type=Path,required=True); p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu"); return p


if __name__=="__main__": audit(parser().parse_args())
