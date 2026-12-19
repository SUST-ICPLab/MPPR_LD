"""Identity-transform control for non-invariant support measurement.

Exploratory supplement; retains the original support results and reports
common normalization and a source-derived nonzero-domain sensitivity alongside.
No image correction or independent brain segmentation is claimed.
"""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from server_diagnosis import (load_checked, regions, build_anatomical_support,
                              robust_normalize, sha, dump, resolve)


def support(image, lesion, fraction=.01):
    return build_anatomical_support(image, lesion, fraction)[0] > 0


def summarize(frame):
    rng = np.random.default_rng(20260920)
    results = {}
    for column in frame:
        if column == "source":
            continue
        values = frame[column].to_numpy(dtype=float)
        boot = np.median(values[rng.integers(len(values), size=(5000, len(values)))], axis=1)
        results[column] = {"median": float(np.median(values)),
                           "median_ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
                           "min": float(values.min()), "max": float(values.max()),
                           "positive_sources": int((values > 0).sum())}
    return results


def run(root, out):
    if out.exists():
        raise RuntimeError("Output exists")
    base = root / "code/ultra"
    real_path = base / "21_top_journal_validation/evaluation/step21_internal_manifest/INTERNAL_TRAIN_VAL_MANIFEST.csv"
    ref_path = base / "16c_multiscale_latent_diffusion/dataset/case_contract_audit.csv"
    syn_path = base / "20_generation_parameter_evaluation/evaluation/step20_new_synthetic_v1_audit/FINAL_DATASET_MANIFEST.csv"
    real = pd.read_csv(real_path, dtype=str)
    ref = pd.read_csv(ref_path, dtype=str).set_index("subject_id")
    syn = pd.read_csv(syn_path, dtype=str)
    if not set(real.split).issubset({"train", "val"}) or not set(ref.split).issubset({"train", "val"}):
        raise RuntimeError("Unexpected source split")
    if not syn.source_split.eq("train").all() or not syn.test_used.str.lower().isin(["false", "0"]).all():
        raise RuntimeError("Synthetic source is not train-only")
    real = real[real.split == "train"]
    syn = syn[syn.branch == "lesion_conditioned"]
    if len(real) != 56 or real.subject_id.nunique() != 56 or len(syn) != 112 or set(real.subject_id) != set(syn.source_subject_id):
        raise RuntimeError("Cohort mismatch")
    out.mkdir(parents=True)
    dump(out / "PROTOCOL.json", {"status": "EXPLORATORY_MEASUREMENT_CONTROL",
        "trigger": "R normalized support differs from R raw in preliminary R/A/G diagnostic; post hoc hypothesis",
        "n_sources": 56, "original_threshold": .01, "bootstrap_seed": 20260920,
        "synthetic_reduction": "median over two variants before source bootstrap",
        "claim_boundary": "Normalization identity control; nonzero source domain is not an independent brain mask",
        "hashes": {"real_manifest": sha(real_path), "synthetic_manifest": sha(syn_path), "script": sha(Path(__file__))}})
    rows = []
    for number, row in enumerate(real.to_dict("records"), 1):
        source = row["subject_id"]
        raw, _ = load_checked(root, row["image_path"], row["image_sha256"])
        lesion, _ = load_checked(root, row["mask_path"], ref.loc[source, "mask_sha256"])
        lesion = lesion > 0
        normalized = robust_normalize(raw, 1, 99)
        sr = support(raw, lesion)
        if abs(sr.mean() - float(ref.loc[source, "support_fraction_128"])) > 1e-7:
            raise RuntimeError("Original support does not reproduce")
        sn = support(normalized, lesion)
        zero = raw == 0
        domain = ~zero | lesion
        added = sn & ~sr
        v = {"source": source,
             "real_raw_support": float(sr.mean()), "real_normalized_support": float(sn.mean()),
             "normalization_only_support_delta": float(sn.mean() - sr.mean()),
             "source_exact_zero_fraction": float(zero.mean()),
             "normalization_added_support_on_source_zero": float((added & zero).mean()),
             "fraction_of_added_support_on_zero": float((added & zero).sum() / max(added.sum(), 1)),
             "real_common_domain_support": float((sn & domain).mean())}
        sample_rows = syn[syn.source_subject_id == source]
        if sorted(sample_rows.variant.tolist()) != ["0", "1"]:
            raise RuntimeError("Variant mismatch")
        variants = []
        for sample in sample_rows.to_dict("records"):
            generated, _ = load_checked(root, sample["image_path"], sample["image_sha256"])
            sg = support(generated, lesion)
            common_g, common_r = sg & domain, sn & domain
            variants.append({"generated_support": float(sg.mean()),
                "original_mixed_scale_delta": float(sg.mean()-sr.mean()),
                "common_normalization_delta": float(sg.mean()-sn.mean()),
                "generated_common_domain_support": float(common_g.mean()),
                "common_normalization_and_domain_delta": float(common_g.mean()-common_r.mean()),
                "common_normalization_support_dice": float(2*(sg&sn).sum()/max(sg.sum()+sn.sum(),1)),
                "common_domain_support_dice": float(2*(common_g&common_r).sum()/max(common_g.sum()+common_r.sum(),1))})
        v.update({k:float(np.median([m[k] for m in variants])) for k in variants[0]})
        rows.append(v)
        print(f"NORMALIZATION_CONTROL {number}/56", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "PRIVATE_CASE_METRICS.csv", index=False)
    dump(out / "AGGREGATE.json", {"status": "COMPLETE_POST_HOC_MEASUREMENT_CONTROL", "n_sources": 56,
        "validation_test_images_read": 0, "metrics": summarize(frame),
        "limitation": "Not a generator repair, independent morphology validation, or new confirmatory endpoint. Original frozen results remain recorded; their anatomical interpretation needs this sensitivity analysis."})
    print("NORMALIZATION_CONTROL_COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asset-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.asset_root, a.out)
