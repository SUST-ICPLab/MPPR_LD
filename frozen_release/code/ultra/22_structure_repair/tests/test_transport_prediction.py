import sys
from pathlib import Path
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import torch
from diagnose_transport_prediction import geometry_inputs,augment,predict_displacement,warp_prediction,displacement_label
from diagnose_linear_capacity import design_rows


class TransportPrediction(unittest.TestCase):
    def test_extra_design_matches_prediction_and_selects_correct_side(self):
        rng = np.random.default_rng(9); f = rng.normal(size=(24,5,6,7)).astype(np.float32)
        gn = rng.uniform(-1,1,size=(5,6,7)).astype(np.float32); base = rng.uniform(-1,1,size=gn.shape).astype(np.float32)
        envelope = np.indices(gn.shape)[0] > 2; extra,normal,d = geometry_inputs(base,envelope)
        coords = np.array([[0,0,0],[4,5,6],[2,3,4]]); ix = tuple(coords.T)
        x = augment(design_rows(f,gn,coords),extra[:,ix[0],ix[1],ix[2]].T); w = rng.normal(size=(2,683))*.001
        raw = x@w.T; expected = np.where(gn[ix] > 0,raw[:,0],raw[:,1]).clip(-1,1)
        actual = predict_displacement(torch.from_numpy(f)[None],torch.from_numpy(gn)[None,None],extra,w)
        np.testing.assert_allclose(actual[ix],expected,atol=1e-7,rtol=1e-5)

    def test_zero_transport_is_identity_and_label_is_damped(self):
        grid = np.indices((9,9,9),dtype=np.float32); base = grid[0]/8-1
        extras,normal,d = geometry_inputs(base,grid[0] > 4)
        out = warp_prediction(base,normal,np.zeros_like(base),np.ones_like(base))
        np.testing.assert_array_equal(out,base)
        np.testing.assert_array_equal(displacement_label(base,base+.5,np.zeros_like(base)),np.zeros_like(base))
        self.assertLessEqual(float(abs(displacement_label(base,base+10,d)).max()),1.)


if __name__ == '__main__': unittest.main()
