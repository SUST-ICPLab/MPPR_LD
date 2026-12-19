#!/usr/bin/env python
"""修复上传到服务器后的 metadata.csv 路径。

用途：
    你的 metadata.csv 里如果还保存着 Windows 本地路径，例如：
        <PROJECT_ROOT>/data/BONBID_HIE/images/xxx.nii.gz

    本脚本会把它改成更适合服务器和项目迁移的相对路径，例如：
        BONBID_HIE/images/xxx.nii.gz

特点：
    1. 只修改 metadata.csv，不修改 images 或 masks 文件。
    2. 默认 dry-run，只预览修改数量。
    3. 正式修改需要加 --apply。
    4. 正式修改前会自动备份 metadata.csv。
"""

from __future__ import annotations

import argparse
import csv
import shutil
from datetime import datetime
from pathlib import Path


# =============================================================================
# 路径配置区：你在服务器上主要修改这里
# =============================================================================

# TODO：改成服务器上真正的 data 根目录。
# 你的截图里应该使用：
#   DEFAULT_DATA_ROOT = Path("code/data")
DEFAULT_DATA_ROOT = Path("code/data")

# TODO：需要处理的数据集。一般不用改。
DATASETS = {
    "BONBID_HIE": {
        "metadata": "metadata.csv",
        "image_dir": "images",
        "mask_dir": "lesion_masks",
    },
    "dHCP": {
        "metadata": "metadata.csv",
        "image_dir": "images",
        "mask_dir": "tissue_masks",
    },
    "FeTA": {
        "metadata": "metadata.csv",
        "image_dir": "images",
        "mask_dir": "tissue_masks",
    },
}

# TODO：如果以后还有别的旧路径前缀，可以加在这里。
# 注意：本脚本主要按“文件名 + 当前数据集目录”重建路径，所以多数情况不需要改这里。
OLD_PATH_PREFIXES = (
    "<PROJECT_ROOT>/data",
    "<PROJECT_ROOT>\\data",
    "E:/organized_data",
    "E:\\organized_data",
)


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def normalize_path_text(text: str) -> str:
    return text.strip().replace("\\", "/")


def strip_known_prefix(path_text: str) -> str:
    text = normalize_path_text(path_text)
    for prefix in OLD_PATH_PREFIXES:
        old = normalize_path_text(prefix).rstrip("/")
        if text == old:
            return ""
        if text.startswith(old + "/"):
            return text[len(old) + 1 :]
    return text


def choose_existing_file(data_root: Path, dataset: str, subdir: str, original_path_text: str) -> str:
    """根据当前服务器文件位置，重建 metadata 中应写入的相对路径。"""
    text = strip_known_prefix(original_path_text)
    name = Path(text).name
    if not name:
        return ""

    dataset_root = data_root / dataset
    preferred = dataset_root / subdir / name
    if preferred.exists():
        return f"{dataset}/{subdir}/{name}"

    # 有些文件名可能不完全一致，兜底在对应目录里按文件名搜索。
    hits = sorted((dataset_root / subdir).glob(f"**/{name}")) if (dataset_root / subdir).exists() else []
    if hits:
        return str(hits[0].relative_to(data_root)).replace("\\", "/")

    # 如果当前服务器上还找不到文件，也先写成标准相对路径，后续完整性检查会指出缺失。
    return f"{dataset}/{subdir}/{name}"


def fix_metadata(data_root: Path, dataset: str, apply: bool) -> dict[str, str]:
    config = DATASETS[dataset]
    metadata_path = data_root / dataset / config["metadata"]
    if not metadata_path.exists():
        return {
            "dataset": dataset,
            "metadata": str(metadata_path),
            "rows": "0",
            "changed_rows": "0",
            "status": "missing_metadata",
        }

    fieldnames, rows = read_csv(metadata_path)
    if "image_path" not in fieldnames:
        return {
            "dataset": dataset,
            "metadata": str(metadata_path),
            "rows": str(len(rows)),
            "changed_rows": "0",
            "status": "missing_image_path_column",
        }

    changed_rows = 0
    for row in rows:
        changed = False
        image_old = row.get("image_path", "")
        image_new = choose_existing_file(data_root, dataset, config["image_dir"], image_old)
        if image_old != image_new:
            row["image_path"] = image_new
            changed = True

        if "mask_path" in fieldnames and row.get("mask_path", "").strip():
            mask_old = row.get("mask_path", "")
            mask_new = choose_existing_file(data_root, dataset, config["mask_dir"], mask_old)
            if mask_old != mask_new:
                row["mask_path"] = mask_new
                changed = True

        if changed:
            changed_rows += 1

    if apply and changed_rows:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = metadata_path.with_name(f"{metadata_path.name}.bak_{timestamp}")
        shutil.copy2(metadata_path, backup_path)
        write_csv(metadata_path, fieldnames, rows)
        status = f"updated_backup={backup_path.name}"
    else:
        status = "dry_run" if changed_rows else "no_change"

    return {
        "dataset": dataset,
        "metadata": str(metadata_path),
        "rows": str(len(rows)),
        "changed_rows": str(changed_rows),
        "status": status,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="修复服务器上传后 metadata.csv 中的旧路径。")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="服务器上的 data 根目录。")
    parser.add_argument("--apply", action="store_true", help="真正写入修改；不加时只 dry-run。")
    args = parser.parse_args()

    if not args.data_root.exists():
        raise FileNotFoundError(f"data 根目录不存在：{args.data_root.resolve()}")

    print(f"[data_root] {args.data_root}")
    print(f"[mode] {'apply' if args.apply else 'dry-run'}")
    for dataset in DATASETS:
        result = fix_metadata(args.data_root, dataset, args.apply)
        print(
            "[{dataset}] rows={rows}, changed_rows={changed_rows}, status={status}, metadata={metadata}".format(
                **result
            )
        )

    if not args.apply:
        print("[next] 如果 changed_rows 数量合理，运行同一命令并加上 --apply 正式修改。")


if __name__ == "__main__":
    main()
