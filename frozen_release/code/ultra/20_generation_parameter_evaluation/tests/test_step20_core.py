from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


common = load_module("step20_common", SCRIPTS / "step20_common.py")
registration = load_module("step20_registration", SCRIPTS / "register_parameter_study.py")


class Step20CoreTests(unittest.TestCase):
    def test_parameter_grid_is_unique_and_contains_frozen_baseline(self):
        candidates = registration.candidates()
        self.assertEqual(len(candidates), 13)
        self.assertEqual(len({item["candidate_id"] for item in candidates}), 13)
        baseline = next(item for item in candidates if item["candidate_id"] == "baseline")
        self.assertEqual(
            tuple(baseline[field] for field in common.PARAMETER_FIELDS),
            (100, 1.5, 100, 1.0),
        )

    def test_parameter_validation_rejects_invalid_steps_and_guidance(self):
        valid = {
            "candidate_id": "valid",
            "stage1_ddim_steps": 100,
            "stage1_guidance_scale": 1.5,
            "stage2_ddim_steps": 100,
            "stage2_guidance_scale": 1.0,
        }
        common.validate_parameters(valid)
        with self.assertRaises(ValueError):
            common.validate_parameters({**valid, "stage1_ddim_steps": 1})
        with self.assertRaises(ValueError):
            common.validate_parameters({**valid, "stage2_guidance_scale": -0.1})

    def test_null_condition_removes_lesion_but_preserves_support(self):
        condition = torch.rand(3, 3, 4, 4, 4)
        result = common.null_conditions(condition)
        self.assertTrue(torch.equal(result[:, :2], torch.zeros_like(result[:, :2])))
        self.assertTrue(torch.equal(result[:, 2], condition[:, 2]))
        self.assertTrue(torch.equal(condition, condition.clone()))

    def test_candidate_lookup_requires_exact_registered_id(self):
        protocol = {"parameter_candidates": registration.candidates()}
        self.assertEqual(common.candidate_by_id(protocol, "baseline")["stage1_ddim_steps"], 100)
        with self.assertRaises(RuntimeError):
            common.candidate_by_id(protocol, "missing")

    def test_parent_composition_preserves_low_for_zero_residual(self):
        low = torch.randn(2, 2, 16, 16, 16)
        residual = torch.zeros(2, 2, 64, 64, 64)
        parent = common.parent_from_parts(low, residual)
        error = float((common.downsample_blocks(parent) - low).abs().max())
        self.assertLess(error, 1e-5)


if __name__ == "__main__":
    unittest.main()
