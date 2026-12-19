import copy,sys,unittest
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_bounded_diversity import require_second_pass


class ClosedAuditBarrierTests(unittest.TestCase):
    def test_failure_missing_independence_and_identity_rejected(self):
        second=dict(all_gates_pass=True,failed_checks=[],seed=20260921,protocol_sha256='fixed')
        independent=dict(second_seed_all_gates_pass=True,failed_checks=[],seed=20260921,protocol_sha256='fixed')
        terminal=dict(exit_code=0)
        require_second_pass(second,independent,terminal,'fixed')
        for index,key,value in [(0,'all_gates_pass',False),(0,'failed_checks',['diversity']),
                (0,'seed',20260920),(0,'protocol_sha256','other'),(1,'second_seed_all_gates_pass',False),
                (1,'failed_checks',['asd']),(1,'seed',20260920),(1,'protocol_sha256','other'),(2,'exit_code',1)]:
            args=copy.deepcopy([second,independent,terminal]);args[index][key]=value
            with self.subTest(index=index,key=key),self.assertRaises(RuntimeError):require_second_pass(*args,'fixed')


if __name__=='__main__':unittest.main()
