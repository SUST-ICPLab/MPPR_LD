#!/usr/bin/env python
"""Add dHCP QC and clinical grouping columns to organized metadata.

This script is read-only for F:\\dhcp. It writes new CSV files under E:\\organized_data\\dHCP.

Important:
- dHCP QC PDFs describe processing/image QC Pass/Fail, not necessarily clinical normality.
- Clinical normal/abnormal labels are applied from a user-provided label CSV/TSV when available.
- Without clinical labels, cases are marked unknown_review rather than normal.
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import tempfile
from pathlib import Path


def read_table(path: Path) -> list[dict[str, str]]:
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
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


def participant_from_subject_id(subject_id: str) -> str:
    match = re.search(r"sub-([A-Za-z0-9]+)", subject_id)
    if not match:
        return subject_id
    return match.group(1)


def subject_dir_name(subject_id: str) -> str:
    match = re.search(r"(sub-[A-Za-z0-9]+)", subject_id)
    if not match:
        raise ValueError(f"Cannot parse subject dir from {subject_id}")
    return match.group(1)


def parse_qc_pdf(pdf_path: Path) -> tuple[str, str]:
    if not pdf_path.exists():
        return "missing_qc_pdf", ""
    with tempfile.TemporaryDirectory() as tmp:
        txt = Path(tmp) / "qc.txt"
        try:
            subprocess.run(["pdftotext", "-layout", str(pdf_path), str(txt)], check=True, capture_output=True)
        except Exception as exc:
            return "qc_text_extract_failed", str(exc)
        text = txt.read_text(encoding="utf-8", errors="ignore")

    # The dHCP MRIQC report has a table ending with a QC column. The Pass/Fail
    # sequence here refers to pipeline components, not clinical diagnosis.
    if re.search(r"Pipeline steps completed:", text, re.I):
        if re.search(r"\bQC\s*\n.*\bFail\b", text, re.I | re.S):
            return "fail", ""
        if re.search(r"\bQC\s*\n.*\bPass\b", text, re.I | re.S):
            return "pass", ""
    if "Fail" in text:
        return "possible_fail", ""
    if "Pass" in text:
        return "possible_pass", ""
    return "unknown_qc", ""


def load_participants(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    rows = read_table(path)
    result = {}
    for row in rows:
        pid = row.get("participant_id", "").strip()
        if pid:
            result[pid] = row
    return result


def normalize_group(value: str) -> str:
    text = value.strip().lower()
    if text in {"normal", "healthy", "control", "typical", "yes"}:
        return "normal"
    if text in {"abnormal", "brain_injury", "injury", "lesion", "pathology", "no"}:
        return "abnormal"
    if text in {"suspected", "suspected_abnormal", "review"}:
        return "suspected_abnormal"
    if text in {"exclude", "excluded"}:
        return "exclude"
    return text or "unknown_review"


def load_clinical_labels(path: Path | None) -> dict[str, str]:
    if path is None or not path.exists():
        return {}
    rows = read_table(path)
    labels = {}
    for row in rows:
        raw_id = (
            row.get("subject_id")
            or row.get("participant_id")
            or row.get("id")
            or row.get("case_id")
            or ""
        ).strip()
        raw_group = (
            row.get("clinical_group")
            or row.get("group")
            or row.get("label")
            or row.get("normal_abnormal")
            or row.get("status")
            or ""
        ).strip()
        if not raw_id or not raw_group:
            continue
        pid = raw_id.replace("sub-", "").split("_ses-", 1)[0]
        labels[pid] = normalize_group(raw_group)
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify dHCP cases by QC and optional clinical labels.")
    parser.add_argument("--source-root", type=Path, default=Path("F:/dhcp"))
    parser.add_argument("--organized-root", type=Path, default=Path("E:/organized_data/dHCP"))
    parser.add_argument("--clinical-labels", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("E:/organized_data/dHCP/metadata_clinical.csv"))
    parser.add_argument("--summary", type=Path, default=Path("reports/dhcp_clinical_group_summary.csv"))
    args = parser.parse_args()

    metadata_path = args.organized_root / "metadata.csv"
    metadata = read_table(metadata_path)
    participants = load_participants(args.source_root / "participants.tsv")
    clinical_labels = load_clinical_labels(args.clinical_labels)

    rows: list[dict[str, str]] = []
    summary: dict[tuple[str, str], int] = {}
    for row in metadata:
        subject_id = row["subject_id"]
        participant = participant_from_subject_id(subject_id)
        sub_dir = subject_dir_name(subject_id)
        qc_pdf = args.source_root / sub_dir / f"{sub_dir}_qc.pdf"
        qc_status, qc_note = parse_qc_pdf(qc_pdf)
        clinical_group = clinical_labels.get(participant, "unknown_review")
        if clinical_group == "normal" and qc_status not in {"pass", "possible_pass"}:
            use_for_training = "review"
        elif clinical_group == "normal":
            use_for_training = "yes"
        elif clinical_group in {"abnormal", "brain_injury", "exclude"}:
            use_for_training = "no"
        else:
            use_for_training = "review"

        participant_info = participants.get(participant, {})
        out_row = dict(row)
        out_row.update(
            {
                "participant_id": participant,
                "qc_status": qc_status,
                "qc_note": qc_note,
                "clinical_group": clinical_group,
                "use_for_training": use_for_training,
                "birth_age": participant_info.get("birth_age", ""),
                "birth_weight": participant_info.get("birth_weight", ""),
                "gender": participant_info.get("gender", ""),
                "singleton": participant_info.get("singleton", ""),
                "qc_pdf": str(qc_pdf).replace("\\", "/") if qc_pdf.exists() else "",
            }
        )
        rows.append(out_row)
        key = (clinical_group, use_for_training)
        summary[key] = summary.get(key, 0) + 1

    write_csv(args.out, rows)
    summary_rows = [
        {"clinical_group": key[0], "use_for_training": key[1], "count": str(count)}
        for key, count in sorted(summary.items())
    ]
    write_csv(args.summary, summary_rows)

    print(f"[metadata] {args.out}")
    print(f"[summary] {args.summary}")
    for item in summary_rows:
        print(f"{item['clinical_group']}, {item['use_for_training']}: {item['count']}")


if __name__ == "__main__":
    main()
