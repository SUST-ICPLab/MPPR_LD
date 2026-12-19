from __future__ import annotations

import csv
import argparse
import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


manifests = load_module("step18_manifests", ROOT / "scripts" / "build_experiment_manifests.py")
runner = load_module("step18_runner", ROOT / "scripts" / "run_step18_experiments.py")
summary = load_module("step18_summary", ROOT / "scripts" / "summarize_step18.py")
closure = load_module("step18_closure", ROOT / "scripts" / "finalize_step18_primary.py")


class Step18CoreTests(unittest.TestCase):
    def test_balanced_cap_limits_repeated_sources(self):
        rows = [
            {"sample_id": f"a{i}", "source_subject_id": "a"} for i in range(8)
        ] + [{"sample_id": f"b{i}", "source_subject_id": "b"} for i in range(8)]
        selected = manifests.balanced_cap(rows, 4, seed=7)
        counts = {source: sum(row["source_subject_id"] == source for row in selected) for source in ("a", "b")}
        self.assertEqual(counts, {"a": 2, "b": 2})

    def test_generator_aligned_split_excludes_generator_train_from_test(self):
        cases = [
            {"subject_id": f"{index:03d}", "volume_group": ("small", "medium", "large")[index % 3]}
            for index in range(8)
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "run_config.json"
            metadata_path = root / "metadata.csv"
            config_path.write_text(json.dumps({"train_indices": [0, 1, 2, 3, 4], "val_indices": [5, 6]}), encoding="utf-8")
            with metadata_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["index", "subject_id"])
                writer.writeheader()
                for index in range(7):
                    writer.writerow({"index": index, "subject_id": f"{index:03d}"})
            assignment, provenance = manifests.assign_generator_aligned_splits(cases, config_path, metadata_path, 11, 0.2)
        self.assertEqual(assignment["005"], "test")
        self.assertEqual(assignment["006"], "test")
        self.assertEqual(assignment["007"], "test")
        self.assertEqual(provenance["007"], "generator_unseen")
        self.assertFalse(any(assignment[f"{index:03d}"] == "test" for index in range(5)))

    def test_reserve_sources_preserves_split_sizes(self):
        cases = [{"subject_id": str(index), "volume_group": "small"} for index in range(6)]
        assignment = {"0": "test", "1": "val", "2": "train", "3": "train", "4": "train", "5": "train"}
        result = manifests.reserve_sources_for_training(assignment, cases, {"0"}, seed=3)
        self.assertEqual(result["0"], "train")
        self.assertEqual(sorted(result.values()), sorted(assignment.values()))

    def test_step16c_loader_requires_passed_gate_and_excludes_null_branch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "image.nii.gz"
            mask = root / "mask.nii.gz"
            image.write_bytes(b"image")
            mask.write_bytes(b"mask")
            qc_path = root / "generated_qc.csv"
            metadata = []
            qc_rows = []
            sample_index = 0
            for subject_index in range(56):
                subject = f"{subject_index:03d}"
                for variant in range(2):
                    for branch in ("lesion_conditioned", "lesion_null"):
                        metadata.append(
                            {
                                "sample_index": sample_index,
                                "sample_id": f"sample_{sample_index}",
                                "subject_id": subject,
                                "source_subject_id": subject,
                                "source_subjects": subject,
                                "source_split": "train",
                                "branch": branch,
                                "variant": variant,
                                "image_path": str(image),
                                "mask_path": str(mask),
                                "lesion_voxels_image": 1 if branch == "lesion_conditioned" else 0,
                            }
                        )
                        qc_rows.append({"sample_index": sample_index, "qc_pass": 1})
                        sample_index += 1
            with qc_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["sample_index", "qc_pass"])
                writer.writeheader()
                writer.writerows(qc_rows)
            config_path = root / "sampling_config.json"
            gate_path = root / "FORMAL_SYNTHETIC_GATE.json"
            config_path.write_text(
                json.dumps(
                    {
                        "schema_version": "step16d_formal_synthetic_export_v1",
                        "primary_step18_branch": "lesion_conditioned",
                        "lesion_null_in_primary_segmentation_augmentation": False,
                        "formal_gate": str(gate_path),
                        "condition_metadata": metadata,
                    }
                ),
                encoding="utf-8",
            )
            gate_path.write_text(
                json.dumps(
                    {
                        "status": "PASS",
                        "step18_authorized": True,
                        "test_used": False,
                        "sampling_config_sha256": manifests.sha256_file(config_path),
                        "final_qc": str(qc_path),
                        "final_qc_sha256": manifests.sha256_file(qc_path),
                    }
                ),
                encoding="utf-8",
            )
            rows = manifests.load_step16c(argparse.Namespace(step16c_config=config_path))
        self.assertEqual(len(rows), 112)
        self.assertEqual(len({row["source_subject_id"] for row in rows}), 56)
        self.assertTrue(all(row["source_type"] == "step16c" for row in rows))

    def test_experiment_contract_rejects_different_test_sets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {}
            for group, subject in (("real_only", "a"), ("step13", "b")):
                path = root / f"{group}.csv"
                with path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=["sample_id", "subject_id", "split", "image_path", "mask_path", "is_synthetic"])
                    writer.writeheader()
                    writer.writerow({"sample_id": subject, "subject_id": subject, "split": "test", "image_path": subject, "mask_path": subject, "is_synthetic": 0})
                paths[group] = path
            with self.assertRaises(RuntimeError):
                runner.validate_experiment_contract(paths, "real_only")

    def test_required_groups_reject_incomplete_final_manifest_set(self):
        outputs = [
            {
                "split": "holdout",
                "manifests": {
                    "real_only": {},
                    "traditional": {},
                    "copy_paste": {},
                    "step16c": {},
                },
            }
        ]
        required = ["real_only", "traditional", "copy_paste", "step13", "step16c"]
        with self.assertRaisesRegex(RuntimeError, "step13"):
            manifests.validate_required_groups(outputs, required)

    def test_closure_accepts_nonprimary_manifest_entries(self):
        manifest_index = {group: {} for group in closure.GROUPS}
        manifest_index["synthetic_only"] = {}
        self.assertTrue(closure.contains_primary_groups(manifest_index))

    def test_closure_rejects_missing_primary_manifest_entry(self):
        manifest_index = {group: {} for group in closure.GROUPS if group != "step13"}
        manifest_index["synthetic_only"] = {}
        self.assertFalse(closure.contains_primary_groups(manifest_index))

    def test_sign_flip_detects_consistent_positive_difference(self):
        pvalue = summary.paired_sign_flip_pvalue([0.1] * 12, random.Random(1), 1000)
        self.assertLess(pvalue, 0.001)

    def test_summary_writes_holm_adjusted_tests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_root = root / "runs"
            output_dir = root / "summary"
            fields = [
                "group",
                "seed",
                "subject_id",
                "generator_provenance",
                "dice",
                "recall",
                "precision",
                "hd95",
                "small_lesion_recall",
                "large_lesion_dice",
            ]
            for group, offset in (("real_only", 0.0), ("step13", 0.1)):
                path = run_root / group / "seed_1" / "segmentation_metrics.csv"
                path.parent.mkdir(parents=True)
                with path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    for subject in ("a", "b", "c"):
                        writer.writerow(
                            {
                                "group": group,
                                "seed": 1,
                                "subject_id": subject,
                                "generator_provenance": "generator_val",
                                "dice": 0.4 + offset,
                                "recall": 0.5 + offset,
                                "precision": 0.6 + offset,
                                "hd95": 10.0 - offset,
                                "small_lesion_recall": 0.3 + offset,
                                "large_lesion_dice": 0.5 + offset,
                            }
                        )
            summary.summarize(
                argparse.Namespace(
                    run_root=run_root,
                    output_dir=output_dir,
                    reference_group="real_only",
                    bootstrap_iterations=50,
                    permutation_iterations=100,
                    seed=1,
                )
            )
            tests = json.loads((output_dir / "statistical_tests.json").read_text(encoding="utf-8"))
            self.assertIn("holm_adjusted_p", tests["step13"]["dice"])

    def test_closure_supplemental_family_excludes_primary_reference(self):
        averaged = {}
        for group_index, group in enumerate(("step16c", "traditional", "copy_paste", "step13")):
            for subject in ("a", "b"):
                for metric in closure.METRICS:
                    averaged[(group, subject, metric)] = 0.5 + group_index * 0.01
        tests, _ = closure.supplemental_comparisons(averaged, bootstrap_iterations=10, seed=1)
        self.assertEqual(set(tests), {"traditional", "copy_paste", "step13"})
        self.assertNotIn("real_only", tests)


if __name__ == "__main__":
    unittest.main()
