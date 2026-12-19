"""Small artificial-volume integration tests; no patient images needed."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_reader_study_v2.py"
spec = importlib.util.spec_from_file_location("reader_v2", SCRIPT)
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)


class BlindingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        image = nib.Nifti1Image(np.ones((5, 6, 7), dtype=np.float32), np.eye(4))
        image.header["descrip"] = b"synthetic source patient identifying metadata"
        image.header.extensions.append(nib.nifti1.Nifti1Extension(6, b"source secret"))
        nib.save(image, str(self.root / "synthetic_source.nii.gz"))
        self.real = self.root / "real.csv"
        self.syn = self.root / "syn.csv"
        pd.DataFrame([{"subject_id": "r1", "split": "val", "image_path": "synthetic_source.nii.gz"}]).to_csv(self.real, index=False)
        pd.DataFrame([{"subject_id": f"s{i}", "source_subject_id": "s1", "source_split": "train", "test_used": "false", "image_path": "synthetic_source.nii.gz", "branch": "lesion_conditioned", "qc_pass": "1"} for i in range(2)]).to_csv(self.syn, index=False)

    def prepare(self, **kwargs):
        return reader.prepare(self.real, self.syn, self.root / "out", self.root,
                              n_real=1, n_synthetic=kwargs.get("n_synthetic", 1), repeat_fraction=1, seed=123)

    def test_reader_material_has_no_answer_or_repeat_hints(self):
        public_dir = self.prepare()
        manifest = pd.read_csv(public_dir / "READER_BLINDED_MANIFEST.csv")
        self.assertEqual(list(manifest), ["blinded_case_id", "image_path"])
        self.assertEqual(len(manifest), 4)
        self.assertEqual(manifest.blinded_case_id.nunique(), 4)
        self.assertTrue(manifest.blinded_case_id.str.match(r"^C[0-9a-f]{24}$").all())
        self.assertNotIn("synthetic_source", manifest.to_csv(index=False))
        for path in manifest.image_path:
            img = nib.load(str(public_dir / path))
            self.assertEqual(bytes(img.header["descrip"]).strip(b"\0"), b"")
            self.assertEqual(len(img.header.extensions), 0)
            np.testing.assert_array_equal(img.get_fdata(), np.ones((5, 6, 7)))
        private = pd.read_csv(self.root / "out/organizer_private/READER_PRIVATE_KEY.csv")
        self.assertEqual(private.source_case_id.nunique(), 2)
        self.assertEqual(int(private.is_repeat.sum()), 2)
        self.assertFalse((public_dir / "READER_PRIVATE_KEY.csv").exists())

    def test_locked_test_is_rejected_before_output(self):
        frame = pd.read_csv(self.real)
        frame["split"] = "test"
        frame.to_csv(self.real, index=False)
        with self.assertRaisesRegex(ValueError, "locked test"):
            self.prepare()
        self.assertFalse((self.root / "out").exists())

    def test_variants_do_not_count_as_independent_sources(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            self.prepare(n_synthetic=2)

    def test_existing_package_cannot_be_overwritten(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, "new directory"):
            self.prepare()


if __name__ == "__main__":
    unittest.main()
