import sys,unittest
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from load_verified_structure_repair import validate_acceptance
from server_diagnosis import AE_HASH


class LoaderBarrierTests(unittest.TestCase):
    def test_missing_or_partial_acceptance_is_rejected_before_file_access(self):
        record=dict(status='PASS_FIXED_SOURCE_ASSISTED_REPAIR_ENGINEERING_ACCEPTANCE',primary_seed=20260920,
            training_seeds=[20260920,20260921],all_quality_gates_pass=True,real_inference_integration_exact=True,
            base_ae_sha256=AE_HASH,native_parameters=4056,required_evidence_sha256={'missing':'digest'})
        for key,value in [('status','TRAIN_COMPLETE'),('all_quality_gates_pass',False),
                ('real_inference_integration_exact',False),('primary_seed',20260921),('training_seeds',[20260920]),
                ('required_evidence_sha256',{}),('native_parameters',1352),('base_ae_sha256','wrong')]:
            candidate={**record,key:value}
            with self.subTest(key=key),patch('load_verified_structure_repair.sha') as checksum:
                with self.assertRaises(RuntimeError):validate_acceptance(candidate)
                checksum.assert_not_called()

    def test_changed_evidence_rejected(self):
        record=dict(status='PASS_FIXED_SOURCE_ASSISTED_REPAIR_ENGINEERING_ACCEPTANCE',primary_seed=20260920,
            training_seeds=[20260920,20260921],all_quality_gates_pass=True,real_inference_integration_exact=True,
            base_ae_sha256=AE_HASH,native_parameters=4056,required_evidence_sha256={'record':'expected'})
        with patch('load_verified_structure_repair.sha',return_value='changed'),self.assertRaises(RuntimeError):
            validate_acceptance(record)


if __name__=='__main__':unittest.main()
