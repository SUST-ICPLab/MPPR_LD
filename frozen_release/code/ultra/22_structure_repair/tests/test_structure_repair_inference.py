import sys
from pathlib import Path
import unittest
from unittest.mock import patch
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import torch
from scipy import ndimage
from structure_repair_inference import condition_geometry,binary_grid,StructureRepairDecoder
from repair_gated_trial import make_gate
from diagnose_edge_position import normal_field


class InferenceTests(unittest.TestCase):
    def test_condition_geometry_matches_registered_operator_and_lesion_guard(self):
        support=np.zeros((128,128,128),bool);support[30:90,35:95,25:85]=True
        support[1:3,1:3,1:3]=True;support[55:57,55:57,55:57]=False
        lesion=np.zeros_like(support);lesion[29:31,50:53,50:53]=True
        signed,normal=condition_geometry(support,lesion)
        labels,_=ndimage.label(support,structure=np.ones((3,3,3)))
        sizes=np.bincount(labels.ravel());sizes[0]=0
        envelope=ndimage.binary_fill_holes(labels==sizes.argmax())
        expected=np.where(envelope,make_gate(support,lesion),-make_gate(support,lesion))
        self.assertTrue(np.array_equal(signed,expected))
        self.assertTrue(np.array_equal(normal,normal_field(envelope)))
        self.assertFalse(signed[ndimage.binary_dilation(lesion,iterations=4)].any())

    def test_invalid_conditions_and_latent_projection_rejected(self):
        for value in [np.zeros((64,64,64)),np.full((128,128,128),.5),np.full((128,128,128),np.nan)]:
            with self.assertRaises(ValueError):binary_grid(value,'condition')
        with self.assertRaises(ValueError):condition_geometry(np.zeros((128,128,128)),np.zeros((128,128,128)))
        # Invalid inputs must fail before any decoder or geometry call.
        with self.assertRaises(RuntimeError):
            StructureRepairDecoder.decode_multiscale(None,torch.zeros(1,2,16,16,16),torch.ones(1,2,64,64,64),[0,0],[1,1],None,None,purpose='generated')


if __name__=='__main__':unittest.main()
