from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import write_json


def read(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile completed internal supplemental audits.")
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    files = {
        "manifest": args.evaluation_root / "step21_internal_manifest/INTERNAL_TRAIN_VAL_LOCK.json",
        "medical_distribution": args.evaluation_root / "step21_medical_encoder_distribution/MEDICAL_ENCODER_DISTRIBUTION.json",
        "morphology": args.evaluation_root / "step21_morphology_topology/MORPHOLOGY_TOPOLOGY_AUDIT.json",
        "privacy": args.evaluation_root / "step21_privacy_internal_val/INTERNAL_PRIVACY_AUDIT.json",
        "stability": args.evaluation_root / "step21_two_variant_stability/TWO_VARIANT_STABILITY.json",
    }
    results = {name: read(path) for name, path in files.items()}
    if any(result.get("test_accessed") is True for result in results.values()):
        raise RuntimeError("a supplemental audit indicates test access")
    output = {
        "status": "COMPLETE_INTERNAL_SUPPLEMENT_EXTERNAL_AND_EXPERT_REMAIN_UNAVAILABLE",
        "production_baseline": "Step16C Stage2",
        "model_selection_status": "STOPPED_NO_MEANINGFUL_PROMOTION_RETAIN_STEP16C",
        "completed": [
            "numeric file audit", "pooled-feature distribution proxy", "counterfactual localization",
            "frozen medical-AE distribution sensitivity", "global support morphology/topology",
            "internal train-vs-validation memorization screen", "two-variant stability",
        ],
        "explicitly_not_performed": [
            "independent external generalization", "expert blinded review", "downstream segmentation",
            "BONBID test reuse", "additional model training or tuning",
        ],
        "results": results,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / "INTERNAL_SUPPLEMENT_COMPLETE.json", output)
    lines = [
        "# 内部补充实验完成记录", "",
        "- 冻结生产基线：Step16C Stage2。", "- 停止结论：STOPPED_NO_MEANINGFUL_PROMOTION_RETAIN_STEP16C。",
        "- 未访问 BONBID test，未训练下游分割，未追加生成模型训练。", "",
        "## 已完成状态", "",
    ]
    lines.extend(f"- {name}: `{result.get('status', 'UNKNOWN')}`" for name, result in results.items())
    lines.extend(["", "## 论文边界", "", "医学 AE 特征属于生成链内部的 learned-feature 敏感性分析；形态结果只覆盖全局前景支持域；隐私结果是内部筛查；双变体结果不能表述为广泛多 seed 稳健性。独立外部泛化和专家盲审仍是证据缺口。", ""])
    (args.out_dir / "INTERNAL_SUPPLEMENT_COMPLETE_ZH.md").write_text("\n".join(lines), encoding="utf-8")
    print("COMPLETE_INTERNAL_SUPPLEMENT_EXTERNAL_AND_EXPERT_REMAIN_UNAVAILABLE")


if __name__ == "__main__":
    main()
