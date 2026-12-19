#!/usr/bin/env python
"""验证上传到服务器后的三套数据是否完整。

你上传到服务器后，文件夹位置通常会变，所以优先修改下面的
“服务器路径配置区”。如果你更喜欢命令行传参，也可以继续使用：

    python validate_uploaded_data.py --data-root /你的服务器/data路径

本脚本只读数据，不会删除、移动、重命名任何数据文件。
脚本只使用 Python 标准库，服务器上不需要先安装 nibabel/scipy。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path


# =============================================================================
# 服务器路径配置区：上传到服务器后，主要改这里
# =============================================================================

# TODO：把这里改成你服务器上 data 文件夹的绝对路径。
# 这个 data 文件夹下面应包含 BONBID_HIE、dHCP、FeTA 三个子文件夹。
# 例子：
#   SERVER_DATA_ROOT = Path("<SERVER_DATA_ROOT>")
#   SERVER_DATA_ROOT = Path("/data/neonatal_mri/data")
SERVER_DATA_ROOT = Path("<PROJECT_ROOT>/code/data")

# TODO：把这里改成你想保存检查报告的位置。
# 如果不改，默认会在当前运行目录下生成 reports/upload_validation。
SERVER_REPORT_DIR = Path("reports/upload_validation")

# TODO：如果你的 metadata.csv 里仍然保存了本地 Windows 旧路径，
# 可以在这里添加“旧路径前缀 -> 服务器新路径前缀”的映射。
# 脚本会先替换路径前缀，再检查文件是否存在。
#
# 例子：
# PATH_REPLACEMENTS = {
#     "E:/organized_data": "<SERVER_DATA_ROOT>",
#     "E:\\organized_data": "<SERVER_DATA_ROOT>",
#     "<PROJECT_ROOT>/data": "<SERVER_DATA_ROOT>",
# }
PATH_REPLACEMENTS: dict[str, str] = {
    # "旧路径前缀": "服务器新路径前缀",
}

# metadata 里的旧路径如果能被脚本自动定位到真实文件，是否仍然记为警告。
# 上传到服务器后路径改变很常见；如果你只关心文件是否完整，保持 False。
# 如果你想强制 metadata.csv 里的路径也必须是服务器上的有效路径，改成 True。
WARN_ON_AUTOCORRECTED_METADATA_PATHS = False

# TODO：如果某个数据集在服务器上的文件夹名字和默认名字不一样，在这里改。
# 默认要求：
#   data/BONBID_HIE
#   data/dHCP
#   data/FeTA
DATASET_ROOT_OVERRIDES: dict[str, Path] = {
    # "BONBID_HIE": Path("/服务器/实际/BONBID_HIE路径"),
    # "dHCP": Path("/服务器/实际/dHCP路径"),
    # "FeTA": Path("/服务器/实际/FeTA路径"),
}


# =============================================================================
# 数据集结构配置区：一般不需要修改
# =============================================================================

DATASETS = {
    "BONBID_HIE": {
        "image_dir": "images",
        "mask_dir": "lesion_masks",
        "metadata": "metadata.csv",
        # BONBID 的 ADC NIfTI 压缩后可能小于 1 MB，所以这里不设得太高。
        "min_image_bytes": 10_000,
        "min_mask_bytes": 1_000,
    },
    "dHCP": {
        "image_dir": "images",
        "mask_dir": "tissue_masks",
        "metadata": "metadata.csv",
        "min_image_bytes": 1_000_000,
        "min_mask_bytes": 10_000,
    },
    "FeTA": {
        "image_dir": "images",
        "mask_dir": "tissue_masks",
        "metadata": "metadata.csv",
        "min_image_bytes": 100_000,
        "min_mask_bytes": 1_000,
    },
}

IMAGE_EXTENSIONS = (".nii.gz", ".nii", ".mha", ".mhd")


@dataclass
class DatasetResult:
    dataset: str
    status: str
    metadata_exists: bool
    metadata_rows: int
    image_files: int
    mask_files: int
    ok_rows: int
    bad_rows: int
    missing_images: int
    missing_masks: int
    small_images: int
    small_masks: int
    bad_metadata_paths: int


def is_medical_file(path: Path) -> bool:
    """判断文件是否是常见医学影像格式。"""
    lower = path.name.lower()
    return path.is_file() and any(lower.endswith(ext) for ext in IMAGE_EXTENSIONS)


def read_csv(path: Path) -> list[dict[str, str]]:
    """读取 CSV，兼容 UTF-8 BOM。"""
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    """写出 CSV；字段名按所有行出现顺序自动合并。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def normalize_metadata_path(raw: str) -> str:
    """统一 metadata 路径分隔符，便于跨 Windows/Linux 检查。"""
    return raw.strip().replace("\\", "/")


def apply_path_replacements(text: str) -> str:
    """把 metadata 中的旧本地路径前缀替换成服务器路径前缀。"""
    normalized = normalize_metadata_path(text)
    for old_prefix, new_prefix in PATH_REPLACEMENTS.items():
        old = normalize_metadata_path(old_prefix).rstrip("/")
        new = normalize_metadata_path(new_prefix).rstrip("/")
        if normalized == old:
            return new
        if normalized.startswith(old + "/"):
            return new + normalized[len(old):]
    return normalized


def dataset_root_for(data_root: Path, dataset: str) -> Path:
    """返回某个数据集在服务器上的实际根目录。"""
    override = DATASET_ROOT_OVERRIDES.get(dataset)
    if override is not None:
        return override
    return data_root / dataset


def resolve_uploaded_path(raw: str, data_root: Path, dataset_root: Path, fallback_dir: Path) -> tuple[Path | None, bool]:
    """解析上传后的文件路径。

    返回值：
    - path：脚本最终认为应该检查的路径
    - metadata_path_valid：metadata 原路径是否直接有效

    如果 metadata 里还是旧机器路径，脚本会尝试：
    1. 使用 PATH_REPLACEMENTS 替换旧路径前缀；
    2. 在当前服务器 data 根目录下查找；
    3. 在当前数据集 images/masks 文件夹里按文件名查找。
    """
    text = apply_path_replacements(raw)
    if not text:
        return None, False

    path = Path(text)
    if path.exists():
        return path, True

    candidates = []
    if not path.is_absolute():
        candidates.extend(
            [
                data_root / path,
                dataset_root / path,
                dataset_root / path.name,
                fallback_dir / path.name,
            ]
        )
    else:
        candidates.append(fallback_dir / path.name)

    for candidate in candidates:
        if candidate.exists():
            return candidate, False
    return candidates[-1] if candidates else path, False


def path_size(path: Path | None) -> int:
    """返回文件大小；文件不存在时返回 0。"""
    if path is None or not path.exists() or not path.is_file():
        return 0
    return path.stat().st_size


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """计算文件 SHA256；适合严格校验，但大数据会比较慢。"""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_dataset(
    data_root: Path,
    dataset: str,
    require_masks: bool,
    hash_files: bool,
) -> tuple[DatasetResult, list[dict[str, str]], list[dict[str, str]]]:
    """检查单个数据集的目录、metadata、图像和 mask。"""
    config = DATASETS[dataset]
    dataset_root = dataset_root_for(data_root, dataset)
    image_dir = dataset_root / config["image_dir"]
    mask_dir = dataset_root / config["mask_dir"]
    metadata_path = dataset_root / config["metadata"]

    image_files = sorted(path for path in image_dir.glob("**/*") if is_medical_file(path)) if image_dir.exists() else []
    mask_files = sorted(path for path in mask_dir.glob("**/*") if is_medical_file(path)) if mask_dir.exists() else []

    issues: list[dict[str, str]] = []
    inventory: list[dict[str, str]] = []
    rows: list[dict[str, str]] = []
    if metadata_path.exists():
        rows = read_csv(metadata_path)
    else:
        issues.append(
            {
                "dataset": dataset,
                "subject_id": "",
                "severity": "ERROR",
                "issue": "缺少 metadata.csv",
                "path": str(metadata_path),
                "detail": "没有找到 metadata.csv",
            }
        )

    ok_rows = 0
    bad_rows = 0
    missing_images = 0
    missing_masks = 0
    small_images = 0
    small_masks = 0
    bad_metadata_paths = 0

    for index, row in enumerate(rows, start=1):
        subject_id = row.get("subject_id", "").strip() or f"row_{index}"
        image_raw = row.get("image_path", "")
        mask_raw = row.get("mask_path", "")
        image_path, image_metadata_ok = resolve_uploaded_path(image_raw, data_root, dataset_root, image_dir)
        mask_path, mask_metadata_ok = resolve_uploaded_path(mask_raw, data_root, dataset_root, mask_dir)

        row_issues: list[str] = []
        image_exists = image_path is not None and image_path.exists() and image_path.is_file()
        mask_exists = mask_path is not None and mask_path.exists() and mask_path.is_file()
        image_bytes = path_size(image_path)
        mask_bytes = path_size(mask_path)

        if not image_exists:
            missing_images += 1
            row_issues.append("缺少图像")
        elif image_bytes < int(config["min_image_bytes"]):
            small_images += 1
            row_issues.append("图像文件过小")

        if require_masks:
            if not mask_raw.strip() or not mask_exists:
                missing_masks += 1
                row_issues.append("缺少mask")
            elif mask_bytes < int(config["min_mask_bytes"]):
                small_masks += 1
                row_issues.append("mask文件过小")

        if WARN_ON_AUTOCORRECTED_METADATA_PATHS and image_raw.strip() and not image_metadata_ok:
            bad_metadata_paths += 1
            row_issues.append("metadata图像路径已被自动修正")
        if WARN_ON_AUTOCORRECTED_METADATA_PATHS and mask_raw.strip() and mask_path is not None and mask_exists and not mask_metadata_ok:
            bad_metadata_paths += 1
            row_issues.append("metadata_mask路径已被自动修正")

        if row_issues:
            bad_rows += 1
            issues.append(
                {
                    "dataset": dataset,
                    "subject_id": subject_id,
                    "severity": "ERROR" if any("缺少" in item for item in row_issues) else "WARN",
                    "issue": ";".join(row_issues),
                    "path": "" if image_path is None else str(image_path),
                    "detail": f"metadata 第 {index} 行; image_bytes={image_bytes}; mask_bytes={mask_bytes}",
                }
            )
        else:
            ok_rows += 1

        inventory_row = {
            "dataset": dataset,
            "subject_id": subject_id,
            "image_path": "" if image_path is None else str(image_path),
            "image_bytes": str(image_bytes),
            "mask_path": "" if mask_path is None else str(mask_path),
            "mask_bytes": str(mask_bytes),
            "status": "OK" if not row_issues else "BAD",
            "issues": ";".join(row_issues),
        }
        if hash_files:
            inventory_row["image_sha256"] = sha256_file(image_path) if image_exists else ""
            inventory_row["mask_sha256"] = sha256_file(mask_path) if mask_exists else ""
        inventory.append(inventory_row)

    status = "OK"
    if not metadata_path.exists() or missing_images or (require_masks and missing_masks):
        status = "ERROR"
    elif small_images or small_masks or bad_metadata_paths:
        status = "WARN"

    result = DatasetResult(
        dataset=dataset,
        status=status,
        metadata_exists=metadata_path.exists(),
        metadata_rows=len(rows),
        image_files=len(image_files),
        mask_files=len(mask_files),
        ok_rows=ok_rows,
        bad_rows=bad_rows,
        missing_images=missing_images,
        missing_masks=missing_masks,
        small_images=small_images,
        small_masks=small_masks,
        bad_metadata_paths=bad_metadata_paths,
    )
    return result, issues, inventory


def result_to_row(result: DatasetResult) -> dict[str, str]:
    """把检查结果转成 CSV 行。"""
    return {
        "dataset": result.dataset,
        "status": result.status,
        "metadata_exists": str(result.metadata_exists),
        "metadata_rows": str(result.metadata_rows),
        "image_files": str(result.image_files),
        "mask_files": str(result.mask_files),
        "ok_rows": str(result.ok_rows),
        "bad_rows": str(result.bad_rows),
        "missing_images": str(result.missing_images),
        "missing_masks": str(result.missing_masks),
        "small_images": str(result.small_images),
        "small_masks": str(result.small_masks),
        "bad_metadata_paths": str(result.bad_metadata_paths),
    }


def write_markdown_report(path: Path, summary_rows: list[dict[str, str]], issue_rows: list[dict[str, str]]) -> None:
    """写出 Markdown 检查报告。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 上传数据完整性检查报告",
        "",
        "## 汇总",
        "",
        "| 数据集 | 状态 | metadata行数 | 图像文件数 | mask文件数 | 正常行 | 异常行 | 缺少图像 | 缺少mask |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            "| {dataset} | {status} | {metadata_rows} | {image_files} | {mask_files} | {ok_rows} | {bad_rows} | {missing_images} | {missing_masks} |".format(
                **row
            )
        )
    lines.extend(["", "## 问题清单", ""])
    if not issue_rows:
        lines.append("没有发现缺失或异常文件。")
    else:
        lines.append("| 数据集 | subject_id | 严重程度 | 问题 | 路径 |")
        lines.append("|---|---|---:|---|---|")
        for row in issue_rows[:200]:
            lines.append(
                f"| {row['dataset']} | {row['subject_id']} | {row['severity']} | {row['issue']} | {row['path']} |"
            )
        if len(issue_rows) > 200:
            lines.append("")
            lines.append(f"这里只显示前 200 条问题。完整清单见：`{path.with_name('uploaded_data_issues.csv')}`。")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="检查服务器上 BONBID_HIE、dHCP、FeTA 三个数据集是否完整。")
    parser.add_argument("--data-root", type=Path, default=SERVER_DATA_ROOT, help="服务器上的 data 根目录。")
    parser.add_argument("--out-dir", type=Path, default=SERVER_REPORT_DIR, help="检查报告输出目录。")
    parser.add_argument("--allow-missing-masks", action="store_true", help="允许 metadata 中 mask_path 为空或 mask 文件缺失。")
    parser.add_argument("--hash", action="store_true", help="为每个文件计算 SHA256，严格但较慢。")
    args = parser.parse_args()

    if not args.data_root.exists():
        raise FileNotFoundError(f"data 根目录不存在：{args.data_root.resolve()}")

    summary_rows: list[dict[str, str]] = []
    issue_rows: list[dict[str, str]] = []
    inventory_rows: list[dict[str, str]] = []

    for dataset in DATASETS:
        result, issues, inventory = validate_dataset(
            args.data_root,
            dataset,
            require_masks=not args.allow_missing_masks,
            hash_files=args.hash,
        )
        summary_rows.append(result_to_row(result))
        issue_rows.extend(issues)
        inventory_rows.extend(inventory)

    write_csv(args.out_dir / "uploaded_data_summary.csv", summary_rows)
    write_csv(args.out_dir / "uploaded_data_issues.csv", issue_rows)
    write_csv(args.out_dir / "uploaded_data_inventory.csv", inventory_rows)
    write_markdown_report(args.out_dir / "uploaded_data_report.md", summary_rows, issue_rows)

    print(f"[data根目录] {args.data_root}")
    for row in summary_rows:
        print(
            "[{dataset}] {status}: metadata行数={metadata_rows}, 图像数={image_files}, mask数={mask_files}, 异常行={bad_rows}".format(
                **row
            )
        )
    print(f"[问题数量] {len(issue_rows)}")
    print(f"[报告] {args.out_dir / 'uploaded_data_report.md'}")

    if any(row["status"] == "ERROR" for row in summary_rows):
        raise SystemExit(2)
    if any(row["status"] == "WARN" for row in summary_rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
