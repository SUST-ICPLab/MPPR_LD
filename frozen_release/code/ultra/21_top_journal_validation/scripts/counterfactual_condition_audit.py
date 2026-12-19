from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd


def resolve(value: str, root: Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else root / p


def load(path: Path) -> np.ndarray:
    x = np.asarray(nib.load(str(path)).get_fdata(dtype=np.float32))
    if x.shape != (128, 128, 128) or not np.isfinite(x).all():
        raise ValueError(f"invalid 3D MRI: {path}, shape={x.shape}")
    return x


def ci(values: np.ndarray, rng: np.random.Generator, repeats: int) -> list[float]:
    if len(values) == 0:
        return [float("nan"), float("nan")]
    boot = np.empty(repeats, dtype=np.float64)
    for i in range(repeats):
        boot[i] = np.median(values[rng.integers(0, len(values), len(values))])
    return [float(v) for v in np.percentile(boot, [2.5, 97.5])]


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired lesion-conditioned vs lesion-null response audit.")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20260804)
    args = ap.parse_args()
    root = args.root.resolve(); df = pd.read_csv(args.manifest, dtype=str).fillna("")
    required = {"source_subject_id", "variant", "branch", "image_path", "annotation_path"}
    if not required.issubset(df.columns):
        raise SystemExit(f"manifest missing: {sorted(required-set(df.columns))}")
    rows = []
    for key, group in df.groupby(["source_subject_id", "variant"], sort=True):
        by_branch = {r["branch"]: r for _, r in group.iterrows()}
        if set(by_branch) != {"lesion_conditioned", "lesion_null"}:
            raise RuntimeError(f"pair {key} does not have exactly conditioned/null branches")
        c, n = by_branch["lesion_conditioned"], by_branch["lesion_null"]
        xc, xn = load(resolve(c["image_path"], root)), load(resolve(n["image_path"], root))
        mask = load(resolve(c["annotation_path"], root)) > 0.5
        if not mask.any():
            raise RuntimeError(f"empty conditioned mask: {key}")
        finite = np.concatenate([xc[np.isfinite(xc)], xn[np.isfinite(xn)]])
        lo, hi = np.percentile(finite, [1, 99]); scale = max(float(hi-lo), 1e-6)
        ac, an = np.clip((xc-lo)/scale, 0, 1), np.clip((xn-lo)/scale, 0, 1)
        support = (np.maximum(np.abs(ac), np.abs(an)) > 0.01)
        outside = support & ~mask
        delta = np.abs(ac-an)
        lesion_delta = float(delta[mask].mean())
        outside_delta = float(delta[outside].mean()) if outside.any() else float("nan")
        ratio = lesion_delta / max(outside_delta, 1e-8)
        rows.append({"source_subject_id": key[0], "variant": key[1],
                     "lesion_voxels": int(mask.sum()), "support_voxels": int(support.sum()),
                     "lesion_abs_delta": lesion_delta, "outside_abs_delta": outside_delta,
                     "condition_response_ratio": ratio,
                     "lesion_signed_delta": float((ac-an)[mask].mean()),
                     "global_abs_delta": float(delta[support].mean())})
    out = pd.DataFrame(rows); args.out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_dir/"COUNTERFACTUAL_PAIR_METRICS.csv", index=False)
    rng = np.random.default_rng(args.seed)
    summary = {"status":"PASS_NUMERIC_REQUIRES_EXPERT_INTERPRETATION","pairs":len(out),
               "unique_sources":int(out.source_subject_id.nunique()),"bootstrap_repeats":args.bootstrap,
               "lesion_abs_delta_median":float(out.lesion_abs_delta.median()),
               "lesion_abs_delta_median_ci95":ci(out.lesion_abs_delta.to_numpy(),rng,args.bootstrap),
               "outside_abs_delta_median":float(out.outside_abs_delta.median()),
               "outside_abs_delta_median_ci95":ci(out.outside_abs_delta.to_numpy(),rng,args.bootstrap),
               "condition_response_ratio_median":float(out.condition_response_ratio.median()),
               "condition_response_ratio_median_ci95":ci(out.condition_response_ratio.to_numpy(),rng,args.bootstrap),
               "fraction_response_ratio_gt_1":float((out.condition_response_ratio>1).mean()),
               "fraction_response_ratio_gt_2":float((out.condition_response_ratio>2).mean()),
               "annotation_semantics":"conditioning mask, not model-predicted segmentation",
               "claim_boundary":"Measures counterfactual localization only; does not establish lesion realism or segmentation accuracy."}
    import json
    (args.out_dir/"COUNTERFACTUAL_AUDIT.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print("PASS_NUMERIC_REQUIRES_EXPERT_INTERPRETATION")


if __name__ == "__main__":
    main()

