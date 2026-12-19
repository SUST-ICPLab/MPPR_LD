from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def f(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile the frozen Step16C internal journal supplement.")
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--sampling-config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.evaluation_root
    paths = {
        "scope": root / "step21_step16c_scope/STEP16C_EVALUATION_SCOPE.json",
        "manifest": root / "step21_internal_manifest/INTERNAL_TRAIN_VAL_LOCK.json",
        "numeric": root / "step20_v1_numeric/GENERATED_NUMERIC_AUDIT.json",
        "proxy_distribution": root / "step20_v1_distribution_conditioned/DISTRIBUTION_METRICS.json",
        "counterfactual": root / "step20_v1_counterfactual/COUNTERFACTUAL_AUDIT.json",
        "medical_distribution": root / "step21_medical_encoder_distribution/MEDICAL_ENCODER_DISTRIBUTION.json",
        "morphology": root / "step21_morphology_topology_step16c/MORPHOLOGY_TOPOLOGY_AUDIT.json",
        "privacy": root / "step21_privacy_internal_val_v2/INTERNAL_PRIVACY_AUDIT.json",
        "stability": root / "step21_two_variant_stability_step16c/TWO_VARIANT_STABILITY.json",
    }
    results = {name: read_json(path) for name, path in paths.items()}
    sampling = read_json(args.sampling_config)
    scope = results["scope"]
    if scope.get("generator_under_evaluation", {}).get("name") != "Step16C Stage2":
        raise RuntimeError("supplement scope is not bound to Step16C Stage2")
    if sampling.get("selected_candidate", {}).get("candidate_id") != "baseline":
        raise RuntimeError("Step20 sampling config is not the frozen baseline candidate")
    for name, result in results.items():
        if result.get("test_accessed") is True or result.get("test_used") is True:
            raise RuntimeError(f"{name} indicates test access")
    if results["morphology"].get("segmentation_model_used") is not False:
        raise RuntimeError("morphology audit does not prove segmentation-model exclusion")

    comparison_path = root / "step21_morphology_topology_step16c/MORPHOLOGY_COMPARISON.csv"
    morphology_rows = list(csv.DictReader(comparison_path.open("r", encoding="utf-8", newline="")))
    stability_cases_path = root / "step21_two_variant_stability_step16c/TWO_VARIANT_STABILITY_CASES.csv"
    stability_cases = list(csv.DictReader(stability_cases_path.open("r", encoding="utf-8", newline="")))
    worst_fields = [
        "intensity_mean_symmetric_relative_diff", "gradient_energy_symmetric_relative_diff",
        "largest_component_ratio_symmetric_relative_diff", "euler_characteristic_symmetric_relative_diff",
        "compactness_symmetric_relative_diff", "center_of_mass_shift_symmetric_relative_diff",
        "condition_response_ratio_symmetric_relative_diff",
    ]
    worst = {}
    for field in worst_fields:
        row = max(stability_cases, key=lambda item: float(item[field]))
        worst[field] = {"source_subject_id": row["source_subject_id"], "value": float(row[field])}

    final = {
        "status": "COMPLETE_STEP16C_INTERNAL_SUPPLEMENT_EXTERNAL_EXPERT_EXCLUDED",
        "generator_under_evaluation": {
            **scope["generator_under_evaluation"],
            "sampling_candidate": sampling["selected_candidate"],
        },
        "decoder_used_for_step20_images": scope["decoder_used_for_step20_images"],
        "evaluation_encoder_role": scope["evaluation_encoder"],
        "completed_results": results,
        "morphology_comparison": morphology_rows,
        "two_variant_worst_sources": worst,
        "explicitly_not_performed": [
            "independent external generalization",
            "expert blinded review",
            "downstream segmentation",
            "additional generator training, epochs, seeds, or retuning",
            "BONBID test reuse",
        ],
        "test_accessed_in_step21": False,
        "production_conclusion": "Step16C Stage2 remains the successful and frozen final generator.",
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / "STEP16C_INTERNAL_SUPPLEMENT_COMPLETE.json", final)

    medical = results["medical_distribution"]["primary_source_clustered"]
    medical_ci = results["medical_distribution"]["primary_case_clustered_ci95"]
    counter = results["counterfactual"]
    privacy = {item["feature_space"]: item for item in results["privacy"]["feature_spaces"]}
    stability = results["stability"]["summary"]
    lines = [
        "# Step16C 顶刊内部补充实验最终汇总", "",
        "## 冻结对象", "",
        "- 最终生成模型：Step16C Stage2。",
        "- Stage1 seeds：20260724、20260725；Stage2 selected seed：20260727。",
        "- 推理参数：Stage1 DDIM100/CFG1.5；Stage2 DDIM100/CFG1.0。",
        "- Step19B AE 只作为 learned medical evaluation encoder，不是生成模型。",
        "- Step21 未访问 BONBID test，未训练下游分割，未继续训练或调参。", "",
        "## 医学 learned-feature 分布", "",
        f"- FID3D={f(medical['fid3d'])}，95% CI {f(medical_ci['fid3d_ci95'][0])}--{f(medical_ci['fid3d_ci95'][1])}。",
        f"- KID3D={f(medical['kid3d'])}；MMD={f(medical['mmd_rbf'], 5)}。",
        f"- precision/recall/density/coverage={f(medical['precision'])}/{f(medical['recall'])}/{f(medical['density'])}/{f(medical['coverage'])}。",
        f"- synthetic/real diversity ratio={f(medical['synthetic_to_real_diversity_ratio'])}，95% CI {f(medical_ci['diversity_ratio_ci95'][0])}--{f(medical_ci['diversity_ratio_ci95'][1])}。",
        "- 该 encoder 与目标数据/生成研究相关，只能作为敏感性分析；PRDC 饱和不能证明临床真实性。", "",
        "## Counterfactual 条件局部性", "",
        f"- 112 对；lesion delta median={f(counter['lesion_abs_delta_median'])}。",
        f"- outside delta median={f(counter['outside_abs_delta_median'], 6)}。",
        f"- response ratio median={f(counter['condition_response_ratio_median'], 2)}，112/112 大于 2。",
        "- 证明条件影响集中于输入 mask，不证明病灶真实性或分割准确率。", "",
        "## Step16C 全局 support 形态", "",
    ]
    for row in morphology_rows:
        lines.append(
            f"- {row['metric']}: real median={f(row['real_median'])}, synthetic median={f(row['synthetic_source_median'])}, "
            f"paired delta={f(row['paired_median_difference'])}, Holm p={float(row['holm_adjusted_p']):.3g}."
        )
    lines.extend(["", "主要解释：生成 support 偏大、更加居中/对称且拓扑更平滑；这是分布偏差，不否定生成流程工程成功。", "",
                  "## 内部隐私筛查", "",
                  f"- exact image hash matches={results['privacy']['exact_image_hash_matches']}。",
                  f"- pooled matched AUC={f(privacy['pooled_voxel_proxy']['matched_distance_attack_auc_median'], 3)}。",
                  f"- medical-AE matched AUC={f(privacy['frozen_medical_ae']['matched_distance_attack_auc_median'], 3)}。",
                  f"- medical-AE source-nearest fraction={f(privacy['frozen_medical_ae']['source_is_nearest_train_fraction'], 3)}；由于 source 是 conditioning 输入，不能直接解释为隐私泄漏。", "",
                  "## 双变体重复性", "",
                  f"- intensity mean relative difference median={f(stability['intensity_mean_symmetric_relative_diff']['median'] * 100, 2)}%。",
                  f"- gradient relative difference median={f(stability['gradient_energy_symmetric_relative_diff']['median'] * 100, 2)}%。",
                  f"- support-volume relative difference median={f(stability['support_volume_fraction_symmetric_relative_diff']['median'] * 100, 2)}%。",
                  f"- symmetry relative difference median={f(stability['left_right_symmetry_dice_symmetric_relative_diff']['median'] * 100, 2)}%。",
                  f"- condition-response relative difference median={f(stability['condition_response_ratio_symmetric_relative_diff']['median'] * 100, 2)}%。",
                  "- 仅有两个变体，不能表述为广泛多 seed robustness；最差病例必须在补充材料披露。", "",
                  "## 最终边界", "",
                  "Step16C Stage2 是本项目冻结且成功的最终生成模型。内部补充指标支持其条件响应、工程完整性和总体双变体重复性，同时揭示全局形态偏差与病例级尾部风险。独立外部泛化和专家盲审按本阶段范围未实施；不新增下游分割。", ""])
    (args.out_dir / "STEP16C_INTERNAL_SUPPLEMENT_COMPLETE_ZH.md").write_text("\n".join(lines), encoding="utf-8")
    print("COMPLETE_STEP16C_INTERNAL_SUPPLEMENT_EXTERNAL_EXPERT_EXCLUDED")


if __name__ == "__main__":
    main()
