from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import load_manifest, load_volume, resolve_path, write_json
from stat_metrics import percentile_ci


def intensity_features(frame: pd.DataFrame, root: Path) -> pd.DataFrame:
    rows = []
    for _, row in frame.iterrows():
        image, _ = load_volume(resolve_path(row["image_path"], root))
        finite = image[np.isfinite(image)]
        lo, hi = np.percentile(finite, [1.0, 99.0])
        normalized = np.clip((np.nan_to_num(image, nan=lo) - lo) / max(hi - lo, 1e-8), 0.0, 1.0)
        support = normalized > 0.025
        gx, gy, gz = np.gradient(normalized)
        rows.append({
            "sample_id": str(row["sample_id"]),
            "intensity_mean": float(normalized[support].mean()),
            "intensity_std": float(normalized[support].std()),
            "gradient_energy": float(np.mean(np.sqrt(gx * gx + gy * gy + gz * gz)[support])),
        })
    return pd.DataFrame(rows)


def pair_change(a: float, b: float) -> tuple[float, float]:
    absolute = abs(a - b)
    relative = 2.0 * absolute / max(abs(a) + abs(b), 1e-12)
    return absolute, relative


def summarize(frame: pd.DataFrame, columns: list[str], repeats: int, seed: int) -> dict[str, dict[str, object]]:
    rng = np.random.default_rng(seed)
    result = {}
    for column in columns:
        values = frame[column].to_numpy(dtype=float)
        boot = [float(np.median(values[rng.integers(0, len(values), len(values))])) for _ in range(repeats)]
        result[column] = {
            "median": float(np.median(values)),
            "iqr": [float(value) for value in np.percentile(values, [25, 75])],
            "median_ci95": percentile_ci(boot),
            "maximum_worst_case": float(np.max(values)),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-variant source-clustered stability analysis.")
    parser.add_argument("--synthetic-manifest", type=Path, required=True)
    parser.add_argument("--learned-features", type=Path, required=True)
    parser.add_argument("--morphology-case-metrics", type=Path, required=True)
    parser.add_argument("--counterfactual-metrics", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--branch", default="lesion_conditioned")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260804)
    args = parser.parse_args()
    root = args.root or Path(__file__).resolve().parents[3]
    synthetic = load_manifest(args.synthetic_manifest)
    synthetic = synthetic[synthetic.get("branch", "") == args.branch].copy().reset_index(drop=True)
    counts = synthetic.groupby("source_subject_id")["variant"].agg(list)
    if len(counts) != 56 or any(set(values) != {"0", "1"} for values in counts):
        raise RuntimeError("two-variant analysis requires variants 0 and 1 for each of 56 sources")
    intensity = intensity_features(synthetic, root)
    morphology = pd.read_csv(args.morphology_case_metrics, dtype={"sample_id": str, "source_subject_id": str, "variant": str})
    morphology = morphology[morphology["kind"] == "synthetic"].copy()
    response = pd.read_csv(args.counterfactual_metrics, dtype={"source_subject_id": str, "variant": str})
    payload = np.load(args.learned_features)
    feature_samples = payload["synthetic_sample_ids"].astype(str)
    feature_values = np.asarray(payload["synthetic_features"], dtype=np.float64)
    feature_lookup = {sample: feature_values[index] for index, sample in enumerate(feature_samples)}

    merged = synthetic[["sample_id", "source_subject_id", "variant"]].merge(intensity, on="sample_id", validate="one_to_one")
    morph_columns = [
        "support_volume_fraction", "largest_component_ratio", "euler_characteristic",
        "compactness", "left_right_symmetry_dice", "center_of_mass_shift",
    ]
    merged = merged.merge(morphology[["sample_id"] + morph_columns], on="sample_id", validate="one_to_one")
    response_columns = ["lesion_abs_delta", "outside_abs_delta", "condition_response_ratio", "global_abs_delta"]
    merged = merged.merge(response[["source_subject_id", "variant"] + response_columns],
                          on=["source_subject_id", "variant"], validate="one_to_one")
    rows = []
    scalar_columns = ["intensity_mean", "intensity_std", "gradient_energy"] + morph_columns + response_columns
    for source, group in merged.groupby("source_subject_id", sort=True):
        group = group.sort_values("variant")
        first, second = group.iloc[0], group.iloc[1]
        row: dict[str, float | str] = {"source_subject_id": str(source)}
        first_feature, second_feature = feature_lookup[str(first["sample_id"])], feature_lookup[str(second["sample_id"])]
        row["learned_feature_l2"] = float(np.linalg.norm(first_feature - second_feature))
        for column in scalar_columns:
            absolute, relative = pair_change(float(first[column]), float(second[column]))
            row[f"{column}_absdiff"] = absolute
            row[f"{column}_symmetric_relative_diff"] = relative
        rows.append(row)
    case_metrics = pd.DataFrame(rows)
    summary_columns = [column for column in case_metrics.columns if column != "source_subject_id"]
    summary = summarize(case_metrics, summary_columns, args.bootstrap, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    case_metrics.to_csv(args.out_dir / "TWO_VARIANT_STABILITY_CASES.csv", index=False)
    write_json(args.out_dir / "TWO_VARIANT_STABILITY.json", {
        "status": "PASS_TWO_VARIANT_STABILITY_REQUIRES_INTERPRETATION",
        "n_sources": len(case_metrics),
        "variants_per_source": 2,
        "analysis_unit": "source subject",
        "relative_difference_definition": "2*abs(v0-v1)/(abs(v0)+abs(v1))",
        "summary": summary,
        "bootstrap_repeats": args.bootstrap,
        "test_accessed": False,
        "claim_boundary": "Only two variants are available per source. Results quantify two-variant repeatability and must not be described as broad 5-10 seed robustness.",
    })
    print("PASS_TWO_VARIANT_STABILITY_REQUIRES_INTERPRETATION")


if __name__ == "__main__":
    main()
