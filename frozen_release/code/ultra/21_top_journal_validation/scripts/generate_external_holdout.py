from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[4]
STEP19B = ROOT / "code/ultra/19b_external_anatomy_generation/scripts"
if str(STEP19B) not in sys.path:
    sys.path.insert(0, str(STEP19B))

from common import (  # noqa: E402
    atomic_torch_save,
    build_anatomical_support,
    make_anatomy_conditions,
    sha256_file,
    torch_load_compatible,
)
from sample_stage2_final_test import (  # noqa: E402
    load_autoencoder,
    load_stage1,
    load_stage2,
    sample_stage1_variant,
    sample_stage2_variant,
)
from stage1_common import low_normalization  # noqa: E402
from stage2_common import residual_scale, upsample_blocks  # noqa: E402


def parse_seeds(value: str) -> list[int]:
    seeds = [int(v.strip()) for v in value.split(",") if v.strip()]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("--sample-seeds must contain at least two unique integers")
    return seeds


def load_conditions(manifest: pd.DataFrame, root: Path, branch: str) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    cond16, cond64, metadata = [], [], []
    for _, row in manifest.iterrows():
        image_path = Path(str(row["image_path"]))
        if not image_path.is_absolute(): image_path = root / image_path
        mask_value = str(row.get("mask_path", ""))
        mask_path = (root / mask_value) if mask_value and not Path(mask_value).is_absolute() else Path(mask_value)
        if not image_path.is_file() or not mask_path.is_file():
            raise FileNotFoundError(f"missing external image/mask: {image_path} / {mask_path}")
        image_nii = nib.load(str(image_path)); image = np.asarray(image_nii.get_fdata(dtype=np.float32))
        lesion_nii = nib.load(str(mask_path)); lesion = np.asarray(lesion_nii.get_fdata(dtype=np.float32))
        if image.shape != (128, 128, 128) or lesion.shape != image.shape:
            raise RuntimeError(f"external subject {row['subject_id']} must be 128^3 image and mask")
        lesion = (lesion > 0.5).astype(np.float32)
        if branch == "lesion_null":
            lesion = np.zeros_like(lesion, dtype=np.float32)
        support, support_stats = build_anatomical_support(image, lesion)
        c16 = make_anatomy_conditions(lesion, support, 16).float()
        c64 = make_anatomy_conditions(lesion, support, 64).float()
        cond16.append(c16); cond64.append(c64)
        metadata.append({
            "subject_id": str(row["subject_id"]), "site": str(row.get("site", "")),
            "branch": branch, "image_path": str(image_path).replace("\\", "/"),
            "source_mask_path": str(mask_path).replace("\\", "/"),
            "support_fraction": float(np.mean(support > 0)),
            "lesion_voxels": int(np.count_nonzero(lesion)),
            "support_stats": support_stats,
            "affine": image_nii.affine.tolist(),
        })
    return torch.stack(cond16), torch.stack(cond64), metadata


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate frozen Step16C/Step19B samples on a locked external holdout.")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--latent-payload", type=Path, required=True,
                    help="Frozen Step19B multiscale payload; supplies train-only normalization only.")
    ap.add_argument("--stage1-checkpoint", type=Path, required=True)
    ap.add_argument("--stage1-sha256", required=True)
    ap.add_argument("--stage1-seed", type=int, default=20260730)
    ap.add_argument("--stage2-checkpoint", type=Path, required=True)
    ap.add_argument("--stage2-sha256", required=True)
    ap.add_argument("--stage2-seed", type=int, default=20260732)
    ap.add_argument("--autoencoder-checkpoint", type=Path, required=True)
    ap.add_argument("--autoencoder-sha256", required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--sample-seeds", default="20260811,20260812,20260813,20260814,20260815")
    ap.add_argument("--sample-batch-size", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args()
    root = args.root.resolve(); device = torch.device(args.device)
    seeds = parse_seeds(args.sample_seeds)
    manifest = pd.read_csv(args.manifest, dtype=str).fillna("")
    required = {"subject_id", "split", "image_path", "mask_path"}
    if not required.issubset(manifest.columns):
        raise SystemExit(f"manifest missing columns: {sorted(required - set(manifest.columns))}")
    if not (manifest["split"] == "external_holdout").all():
        raise SystemExit("external sampler refuses any split other than external_holdout")
    if manifest["subject_id"].duplicated().any():
        raise SystemExit("external manifest has duplicate subject_id")
    payload = torch_load_compatible(args.latent_payload, "cpu")
    low_mean, low_std = low_normalization(payload, device)
    residual_rms = residual_scale(payload, device)
    parent = payload["normalization"]["parent"]
    parent_mean = torch.as_tensor(parent["channel_mean"], device=device, dtype=torch.float32).view(1, 2, 1, 1, 1)
    parent_std = torch.as_tensor(parent["channel_std"], device=device, dtype=torch.float32).view(1, 2, 1, 1, 1)
    stage1, schedule1 = load_stage1(args.stage1_checkpoint, args.stage1_sha256, args.stage1_seed, device)
    stage2, schedule2 = load_stage2(args.stage2_checkpoint, args.stage2_sha256, args.stage2_seed, device)
    autoencoder, _ = load_autoencoder(args.autoencoder_checkpoint, args.autoencoder_sha256, device)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest_rows = []
    for branch in ("lesion_conditioned", "lesion_null"):
        c16, c64, metadata = load_conditions(manifest, root, branch)
        image_dir = args.output_dir / "images" / branch; mask_dir = args.output_dir / "annotations" / branch
        image_dir.mkdir(parents=True); mask_dir.mkdir(parents=True)
        for seed_index, seed in enumerate(seeds):
            low = sample_stage1_variant(stage1, schedule1, c16, seed, low_mean, low_std, device, args.sample_batch_size)
            residual = sample_stage2_variant(stage2, schedule2, low, c64, seed + 100000, low_mean, low_std, residual_rms, device, args.sample_batch_size)
            parent_norm = upsample_blocks(low.to(device).float()) + residual.to(device).float()
            raw_latent = parent_norm * parent_std + parent_mean
            with torch.inference_mode():
                decoded = autoencoder.decode(raw_latent).float().cpu().numpy()[:, 0]
            if not np.isfinite(decoded).all():
                raise RuntimeError(f"non-finite decoded output for {branch}, seed={seed}")
            for index, meta in enumerate(metadata):
                sid = meta["subject_id"]; sample_id = f"external_{branch}_{sid}_seed{seed}"
                ref = nib.load(meta["image_path"])
                image_path = image_dir / f"{sample_id}.nii.gz"
                nib.save(nib.Nifti1Image(decoded[index].astype(np.float32), ref.affine, ref.header), str(image_path))
                src_mask = nib.load(meta["source_mask_path"]); mask = np.asarray(src_mask.get_fdata(dtype=np.float32))
                if branch == "lesion_null": mask = np.zeros_like(mask)
                annotation_path = mask_dir / f"{sample_id}_condition.nii.gz"
                nib.save(nib.Nifti1Image(mask.astype(np.float32), src_mask.affine, src_mask.header), str(annotation_path))
                manifest_rows.append({
                    "sample_id": sample_id, "subject_id": sid, "source_subject_id": sid,
                    "source_split": "external_holdout", "branch": branch, "lesion_state": int(branch == "lesion_conditioned"),
                    "sample_seed": seed, "stage1_ddim_steps": 100, "stage1_guidance_scale": 1.5,
                    "stage2_ddim_steps": 100, "stage2_guidance_scale": 1.0,
                    "image_path": str(image_path.relative_to(root)).replace("\\", "/"),
                    "annotation_path": str(annotation_path.relative_to(root)).replace("\\", "/"),
                    "annotation_semantics": "conditioning_mask_not_model_prediction",
                    "image_sha256": sha256_file(image_path), "annotation_sha256": sha256_file(annotation_path),
                    "test_used": False,
                })
    pd.DataFrame(manifest_rows).to_csv(args.output_dir / "external_generated_manifest.csv", index=False)
    torch.save({"status": "EXTERNAL_HOLDOUT_GENERATION_COMPLETE", "seeds": seeds,
                "checkpoint_sha256": {"stage1": args.stage1_sha256, "stage2": args.stage2_sha256, "autoencoder": args.autoencoder_sha256},
                "official_validation_used": False, "test_used": False}, args.output_dir / "generation_provenance.pt")
    print(f"[done] generated {len(manifest_rows)} external holdout samples")


if __name__ == "__main__":
    main()

