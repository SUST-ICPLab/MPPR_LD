"""Train-only R/A/G and bounded oracle diagnosis with frozen Step16C assets.

All patient-level outputs belong outside the public release. No training is run.
Support/distance regions are proxies, not independently validated tissue masks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from PIL import Image, ImageDraw

RELEASE = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(RELEASE / "code/ultra/16c_multiscale_latent_diffusion/scripts"))
from common import build_anatomical_support, upsample_blocks, downsample_blocks
from audit_stage1_low16 import load_autoencoder, decode_parent_normalized
from train_highres_autoencoder import robust_normalize
from stage1_common import low_normalization, CosineVSchedule
from stage2_common import residual_scale, build_model, residual_ddim_v_sample

AE_HASH = "F3D4968159F75A78EBDB4E5CF20C266089139C56835878CDDD4C45201C51C361"
STAGE2_HASH = "D9CC521F229B42DB390A79DACCEFB26E35EFC24DE0171EF73812D91F9104C7FD"
DATASET_HASH = "E229144749F57221FE5ED7A1D5FF8D64E0190258249FF528E4D68E194CBEC71A"
THRESHOLDS = (0.005, 0.01, 0.02, 0.05)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def resolve(root, value):
    value = str(value).replace("\\", "/")
    # Explicit remapping of original project roots; no recursive data discovery.
    for marker in ("data-new/", "code/"):
        if marker in value:
            return root / value[value.index(marker):]
    path = Path(value)
    return path if path.is_absolute() else root / path


def load_checked(root, value, expected):
    path = resolve(root, value)
    if not expected or sha(path) != expected.upper():
        raise RuntimeError("MRI/annotation identity mismatch")
    image = nib.load(str(path))
    array = image.get_fdata(dtype=np.float32)
    if array.shape != (128, 128, 128) or not np.isfinite(array).all():
        raise RuntimeError("Invalid MRI shape or finite values")
    return array, image


def write_working_copy(path, array, affine):
    if path.exists():
        raise RuntimeError("Refusing to overwrite a working image")
    path.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(np.asarray(array, dtype=np.float32), affine)
    image.set_qform(affine, code=2)
    image.set_sform(affine, code=2)
    # Work-grid coordinates, not a claim of recovered scanner geometry.
    image.header.set_xyzt_units("unknown")
    nib.save(image, str(path))
    reread = nib.load(str(path))
    if not np.array_equal(reread.get_fdata(dtype=np.float32), array):
        raise RuntimeError("Working copy changed voxel values")
    if not np.allclose(reread.affine, affine, rtol=0, atol=1e-5):
        raise RuntimeError("Working copy geometry round trip failed")


def regions(raw, lesion):
    support, _ = build_anatomical_support(raw, lesion)
    support = support > 0
    labels, _ = ndimage.label(support, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(labels.ravel()); sizes[0] = 0
    envelope = ndimage.binary_fill_holes(labels == int(np.argmax(sizes)))
    # Regions deliberately use voxel distances until physical geometry is verified.
    outside = ndimage.distance_transform_edt(~envelope)
    inside = ndimage.distance_transform_edt(envelope)
    protected = ndimage.binary_dilation(lesion, iterations=2)
    masks = {"interior": (inside > 3) & ~protected,
             "outside_0_2": (outside > 0) & (outside <= 2) & ~protected,
             "outside_2_4": (outside > 2) & (outside <= 4) & ~protected,
             "outside_4_8": (outside > 4) & (outside <= 8) & ~protected,
             "outside_gt8": (outside > 8) & ~protected,
             "lesion": lesion,
             "lesion_ring": ndimage.binary_dilation(lesion, iterations=3) & ~lesion & envelope}
    if any(not mask.any() for mask in masks.values()):
        raise RuntimeError("Empty diagnostic region")
    return support, envelope, masks


def measure(array, source, group, variant, lesion, support, masks, reference):
    result = {"source": source, "group": group, "variant": variant}
    for threshold in THRESHOLDS:
        derived, stats = build_anatomical_support(array, lesion, threshold)
        derived = derived > 0
        suffix = str(threshold).replace(".", "p")
        result[f"support_{suffix}"] = float(derived.mean())
        result[f"support_dice_{suffix}"] = float(2 * (derived & support).sum() / (derived.sum() + support.sum()))
        if threshold == 0.01:
            result["modal_background"] = stats["background_level"]
            result["dynamic_range"] = stats["dynamic_range"]
            result["support_extra_fraction"] = float((derived & ~support).mean())
            result["support_missed_fraction"] = float((support & ~derived).mean())
    for name, mask in masks.items():
        values = array[mask]
        reference_values = reference[mask]
        result[f"{name}_mean"] = float(values.mean())
        result[f"{name}_p95"] = float(np.percentile(values, 95))
        if name.startswith("outside"):
            # Same paired source region and real normalization, not re-normalized per output.
            result[f"{name}_excess_mean"] = float(values.mean() - reference_values.mean())
            background = float(np.median(reference_values))
            result[f"{name}_absdev_real_median"] = float(np.abs(values - background).mean())
    result["lesion_signed_contrast"] = result["lesion_mean"] - result["lesion_ring_mean"]
    return result


def panels(path, arrays, envelope, title):
    width, height = 192, 192
    canvas = Image.new("RGB", (len(arrays) * width, 3 * (height + 26) + 26), "black")
    draw = ImageDraw.Draw(canvas); draw.text((4, 6), title, fill="white")
    for a in range(3):
        for col, (name, data) in enumerate(arrays.items()):
            section = np.rot90(np.take(data, 64, axis=a))
            gray = np.clip((section + 1) * 127.5, 0, 255).astype(np.uint8)
            rgb = np.repeat(gray[..., None], 3, axis=2)
            mask = np.rot90(np.take(envelope, 64, axis=a))
            edge = mask ^ ndimage.binary_erosion(mask)
            rgb[edge] = [255, 100, 40]
            image = Image.fromarray(rgb).resize((width, height))
            y = 26 + a * (height + 26)
            canvas.paste(image, (col * width, y + 26))
            draw.text((col * width + 3, y + 6), f"{name} / array axis {a}", fill="white")
    canvas.save(path)


def summarize(frame):
    numeric = [c for c in frame if c not in {"source", "group", "variant"}]
    grouped = frame.groupby(["source", "group"])[numeric].median().reset_index()
    output = {}
    for group, rows in grouped.groupby("group"):
        output[group] = {"n_sources": len(rows), "metrics": {c: {
            "median": float(rows[c].median()), "p10": float(rows[c].quantile(.1)),
            "p90": float(rows[c].quantile(.9))} for c in numeric}}
    return output


def run(args):
    started = time.time()
    root, out = args.asset_root.resolve(), args.out.resolve()
    if out.is_relative_to(RELEASE):
        raise RuntimeError("Patient-level outputs must be outside the public release")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    base = root / "code/ultra"
    ae_path = base / "14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt"
    s2_path = base / "16c_multiscale_latent_diffusion/outputs/step16c_stage2_qres64_bc40_seed20260727/checkpoints/best.pt"
    data_path = base / "16c_multiscale_latent_diffusion/dataset/step16c_multiscale_latents.pt"
    for path, expected in ((ae_path, AE_HASH), (s2_path, STAGE2_HASH), (data_path, DATASET_HASH)):
        if sha(path) != expected:
            raise RuntimeError("Frozen model/dataset hash mismatch: " + path.name)
    code_hash = sha(RELEASE / "code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py")
    if code_hash != "87945CA54BABC85E59EFC2A8409C2FCEB46F7EB4C89646A6B24DB9C6ECE46434":
        raise RuntimeError("Frozen decoder implementation changed")
    manifest_path = base / "21_top_journal_validation/evaluation/step21_internal_manifest/INTERNAL_TRAIN_VAL_MANIFEST.csv"
    synth_path = base / "20_generation_parameter_evaluation/evaluation/step20_new_synthetic_v1_audit/FINAL_DATASET_MANIFEST.csv"
    ref_path = base / "16c_multiscale_latent_diffusion/dataset/case_contract_audit.csv"
    real = pd.read_csv(manifest_path, dtype=str).fillna("")
    ref = pd.read_csv(ref_path, dtype=str).fillna("")
    if not set(real.split).issubset({"train", "val"}) or not set(ref.split).issubset({"train", "val"}):
        raise RuntimeError("Unexpected split in source records")
    real = real[real.split == "train"].sort_values("subject_id")
    ref = ref[ref.split == "train"].set_index("subject_id", verify_integrity=True)
    syn = pd.read_csv(synth_path, dtype=str).fillna("")
    if not syn.source_split.eq("train").all() or not syn.test_used.str.lower().isin(["false", "0"]).all():
        raise RuntimeError("Synthetic data not exclusively train")
    syn = syn[syn.branch == "lesion_conditioned"]
    if len(real) != 56 or real.subject_id.nunique() != 56 or len(syn) != 112:
        raise RuntimeError("Cohort size mismatch")
    if set(syn.source_subject_id) != set(real.subject_id):
        raise RuntimeError("Source identity mismatch")
    if any(sorted(g.variant.tolist()) != ["0", "1"] for _, g in syn.groupby("source_subject_id")):
        raise RuntimeError("Variant identity mismatch")
    payload = torch.load(data_path, map_location="cpu", weights_only=False)
    indices = [int(i) for i in payload["split_indices"]["train"]]
    if any(payload["metadata"][i]["split"] != "train" for i in indices):
        raise RuntimeError("Payload train indices invalid")
    lookup = {str(payload["metadata"][i]["subject_id"]): pos for pos, i in enumerate(indices)}
    if set(lookup) != set(real.subject_id):
        raise RuntimeError("Payload source mismatch")
    low = payload["low_targets"][indices].clone()
    residual = payload["residual_targets"][indices].clone()
    condition = payload["conditions_64"][indices].clone()
    pm = torch.as_tensor(payload["normalization"]["parent"]["channel_mean"], device=device).view(1, 2, 1, 1, 1)
    ps = torch.as_tensor(payload["normalization"]["parent"]["channel_std"], device=device).view(1, 2, 1, 1, 1)
    lm, ls = low_normalization(payload, device)
    rs = residual_scale(payload, device)
    del payload  # Combined file includes val latents; only train subset is analyzed.
    # Preselect four sources by lesion-size quartile midpoint; never by generated quality.
    ordered = ref.loc[real.subject_id].assign(size=lambda x: x.lesion_voxels_128.astype(int)).sort_values(["size"])
    selected = [str(ordered.index[int((i + .5) * len(ordered) / 4)]) for i in range(4)]
    protocol = {"status": "EXPLORATORY_DIAGNOSIS", "train_sources": 56,
        "oracle_sources": selected, "oracle_selection": "lesion-volume quartile midpoints before measuring new outcomes",
        "oracle_count": args.oracle_count, "oracle_steps": 100, "oracle_cfg": 1.,
        "oracle_seed": 20264001, "thresholds": THRESHOLDS,
        "distance_bands_voxels": [[0, 2], [2, 4], [4, 8], [8, None]],
        "mask_status": "source-support-derived proxy; NOT independent tissue annotation",
        "geometry": "source processed working grid; no recovered scanner-world anatomy claim",
        "validation_images_evaluated": 0, "test_images_or_latents_read": False,
        "combined_train_val_latent_archive_deserialized": True, "analysis_subset": "train only",
        "hashes": {"autoencoder": AE_HASH, "stage2": STAGE2_HASH, "dataset": DATASET_HASH,
                   "manifest": sha(manifest_path), "synthetic_manifest": sha(synth_path), "script": sha(Path(__file__))}}
    dump(out / "PROTOCOL.json", protocol)
    ae = load_autoencoder(ae_path, device)
    rows, geometry, preview = [], [], {}
    with torch.inference_mode():
        for number, row in enumerate(real.to_dict("records"), 1):
            source = row["subject_id"]; pos = lookup[source]
            raw, original = load_checked(root, row["image_path"], row["image_sha256"])
            lesion_raw, mask_image = load_checked(root, row["mask_path"], ref.loc[source, "mask_sha256"])
            if not np.allclose(original.affine, mask_image.affine, rtol=0, atol=1e-5):
                raise RuntimeError("Source image-mask geometry mismatch")
            lesion = lesion_raw > 0
            support, envelope, masks = regions(raw, lesion)
            if abs(support.mean() - float(ref.loc[source, "support_fraction_128"])) > 1e-7:
                raise RuntimeError("Frozen source support failed to reproduce")
            real_normalized = robust_normalize(raw, 1., 99.)
            a = decode_parent_normalized(ae, upsample_blocks(low[pos:pos+1]) + residual[pos:pos+1], pm, ps, device)
            rows.append(measure(raw, source, "R_raw", 0, lesion, support, masks, raw))
            rows.append(measure(real_normalized, source, "R_normalized", 0, lesion, support, masks, real_normalized))
            rows.append(measure(a, source, "A", 0, lesion, support, masks, real_normalized))
            write_working_copy(out / "images" / f"{source}_A.nii.gz", a, original.affine)
            display = {"R normalized": real_normalized, "A": a}
            for sample in syn[syn.source_subject_id == source].to_dict("records"):
                generated, gi = load_checked(root, sample["image_path"], sample["image_sha256"])
                annotation, mi = load_checked(root, sample["annotation_path"], sample["annotation_sha256"])
                if not np.array_equal(annotation > 0, lesion) or not np.allclose(gi.affine, mi.affine, atol=1e-5):
                    raise RuntimeError("Generated image/annotation mismatch")
                rows.append(measure(generated, source, "G", sample["variant"], lesion, support, masks, real_normalized))
                target = out / "images" / f"{source}_G{sample['variant']}.nii.gz"
                write_working_copy(target, generated, original.affine)
                geometry.append({"source": source, "variant": sample["variant"], "source_sha256": sample["image_sha256"],
                    "working_copy_sha256": sha(target), "array_unchanged": True,
                    "source_vs_generated_affine_equal": bool(np.allclose(original.affine, gi.affine, rtol=0, atol=1e-5)),
                    "old_qform_code": int(gi.header["qform_code"]), "old_sform_code": int(gi.header["sform_code"]),
                    "new_qform_code": 2, "new_sform_code": 2})
                display[f"G{sample['variant']}"] = generated
            write_working_copy(out / "images" / f"{source}_lesion.nii.gz", lesion_raw, original.affine)
            if source in selected:
                preview[source] = (display, envelope, raw, lesion, support, masks, original.affine)
                panels(out / f"preview_{selected.index(source)+1}.png", display, envelope, "Exploratory working-array QC; orange=source proxy envelope")
            pd.DataFrame(rows).to_csv(out / "CASE_METRICS.csv", index=False)
            print(f"R/A/G {number}/56; elapsed={time.time()-started:.1f}s", flush=True)
    dump(out / "RAG_SUMMARY.json", summarize(pd.DataFrame(rows)))
    pd.DataFrame(geometry).to_csv(out / "GEOMETRY_REEXPORT.csv", index=False)
    print("RAG_COMPLETE", flush=True)
    oracle_checks = []
    if args.oracle_count:
        checkpoint = torch.load(s2_path, map_location="cpu", weights_only=False)
        if checkpoint.get("test_used") is not False:
            raise RuntimeError("Stage2 isolation metadata invalid")
        model = build_model(checkpoint["model_config"], use_checkpoint=False).to(device)
        model.load_state_dict(checkpoint["ema_model_state"])
        model.eval().requires_grad_(False)
        diffusion = checkpoint["run_contract"]["diffusion"]
        schedule = CosineVSchedule(int(diffusion["timesteps"]), device, float(diffusion["cosine_offset"]))
        del checkpoint
        noise = torch.randn((56, 2, 64, 64, 64), generator=torch.Generator(device="cpu").manual_seed(20264001))
        with torch.inference_mode():
            for index, source in enumerate(selected[:args.oracle_count], 1):
                pos = lookup[source]
                print(f"ORACLE_START {index}/{args.oracle_count}", flush=True)
                res = residual_ddim_v_sample(model, schedule, (low[pos:pos+1].to(device)-lm)/ls,
                    condition[pos:pos+1].to(device), noise[pos:pos+1].to(device), 100, 1., False) * rs
                q_error = float(downsample_blocks(res).abs().max())
                if q_error >= 1e-5:
                    raise RuntimeError("Oracle residual violated Q projection")
                o = decode_parent_normalized(ae, upsample_blocks(low[pos:pos+1]).to(device)+res, pm, ps, device)
                display, envelope, raw, lesion, support, masks, affine = preview[source]
                rows.append(measure(o, source, "O", 0, lesion, support, masks, display["R normalized"]))
                write_working_copy(out / "images" / f"{source}_O.nii.gz", o, affine)
                display["O true-low"] = o
                panels(out / f"oracle_preview_{index}.png", display, envelope, "Diagnostic only: true-low oracle; same normalization and array grid")
                oracle_checks.append({"source": source, "q_max_abs": q_error})
                pd.DataFrame(rows).to_csv(out / "CASE_METRICS.csv", index=False)
                print(f"ORACLE_DONE {index}/{args.oracle_count}; elapsed={time.time()-started:.1f}s", flush=True)
        del model
    frame = pd.DataFrame(rows)
    matched = frame[frame.source.isin(selected[:args.oracle_count])]
    result = {"status": "COMPLETE_DIAGNOSTIC_NOT_TRAINING_OR_QUALITY_PROMOTION", "all_train": summarize(frame),
        "oracle_matched_subset": summarize(matched) if args.oracle_count else {},
        "oracle_checks": oracle_checks, "runtime_seconds": time.time()-started,
        "geometry_mismatches": sum(not row["source_vs_generated_affine_equal"] for row in geometry),
        "reexported_G_arrays_verified_unchanged": len(geometry),
        "peak_gpu_gb": torch.cuda.max_memory_allocated()/1024**3,
        "torch": torch.__version__, "device": torch.cuda.get_device_name(0),
        "limitations": "Train-only exploratory localization. Support envelopes are not independent brain masks. Four-source oracle is not cohort-wide validation. No expert review or new model training."}
    dump(out / "SUMMARY.json", result)
    print("COMPLETE " + json.dumps({k:result[k] for k in ("runtime_seconds", "peak_gpu_gb", "geometry_mismatches")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--oracle-count", type=int, choices=(0, 1, 4), default=4)
    args = parser.parse_args()
    run(args)
