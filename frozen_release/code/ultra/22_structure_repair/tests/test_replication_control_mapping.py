import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from replicate_conditioned_residual import map_control_state


class MappingTests(unittest.TestCase):
    def test_nonzero_control_is_exact_and_extra_heads_zero(self):
        source={'weight':torch.arange(12.).reshape(2,6),'bias':torch.tensor([.1,-.3])}
        template={'intensity.weight':torch.ones(2,6),'intensity.bias':torch.ones(2),
                  'inner_transport.paired.weight':torch.ones(3),'paired_intensity.bias':torch.ones(1)}
        mapped=map_control_state(source,template)
        for k,v in source.items():
            self.assertTrue(torch.equal(v,mapped['intensity.'+k]))
            self.assertNotEqual(v.data_ptr(),mapped['intensity.'+k].data_ptr())
        self.assertFalse(mapped['inner_transport.paired.weight'].any())
        self.assertFalse(mapped['paired_intensity.bias'].any())
        self.assertTrue(template['paired_intensity.bias'].any())

    def test_wrong_shape_and_nonfinite_control_rejected(self):
        template={'intensity.weight':torch.zeros(2,6),'intensity.bias':torch.zeros(2)}
        for weight in [torch.zeros(1,6),torch.full((2,6),float('nan'))]:
            with self.assertRaises(ValueError):
                map_control_state({'weight':weight,'bias':torch.zeros(2)},template)


if __name__=='__main__':unittest.main()
