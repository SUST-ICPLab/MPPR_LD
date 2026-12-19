"""Artificial-data tests for spatial and measurement contracts."""
import sys
from pathlib import Path
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np
import nibabel as nib
from server_diagnosis import write_working_copy, resolve, build_anatomical_support, robust_normalize


class DiagnosticContracts(unittest.TestCase):
    def test_reexport_preserves_voxels_and_explicit_work_grid(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "work.nii.gz"
            array = np.arange(8*9*10, dtype=np.float32).reshape(8,9,10)
            affine = np.diag([1.2, 1.3, 1.4, 1.])
            affine[:3, 3] = [3, -4, 5]
            write_working_copy(path, array, affine)
            image = nib.load(str(path))
            np.testing.assert_array_equal(image.get_fdata(dtype=np.float32), array)
            np.testing.assert_allclose(image.affine, affine, atol=1e-5)
            self.assertEqual(int(image.header['qform_code']), 2)
            self.assertEqual(int(image.header['sform_code']), 2)
            with self.assertRaisesRegex(RuntimeError, "overwrite"):
                write_working_copy(path, array, affine)

    def test_normalization_alone_can_change_zero_excluding_support(self):
        image = np.full((20,20,20), -.4, dtype=np.float32)
        image[:5] = 0.  # simulated padding, excluded by the original rule
        image[6:14,6:14,6:14] = 2.
        lesion = np.zeros_like(image, dtype=bool)
        raw_support = build_anatomical_support(image, lesion)[0] > 0
        normalized = robust_normalize(image, 1, 99)
        normalized_support = build_anatomical_support(normalized, lesion)[0] > 0
        self.assertFalse(raw_support[:5].any())
        self.assertTrue(normalized_support[:5].all())
        self.assertGreater(normalized_support.sum(), raw_support.sum())

    def test_old_absolute_paths_map_to_explicit_asset_root(self):
        root = Path('/controlled/assets')
        self.assertEqual(resolve(root, '/legacy/project/data-new/BONBID_HIE/images/example.nii.gz'),
                         root/'data-new/BONBID_HIE/images/example.nii.gz')
        self.assertEqual(resolve(root, 'code/example.json'), root/'code/example.json')


if __name__ == '__main__':
    unittest.main()
