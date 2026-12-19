import copy,sys,unittest
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from replicate_bounded_diversity import require_first_pass

class ReplicationBarrierTests(unittest.TestCase):
    def test_rejects_each_unmet_requirement(self):
        selection=dict(seed=20260920,selected='B3_boundary',results={'B3_boundary':{'pass':True}},expanded_checks={'pass':True})
        verified=dict(records_verified=True,engineering_screen_pass=True,bounded_diversity_training_verified=True)
        safety=dict(seed=20260920,checks={'diversity':True,'locality':True})
        independent=dict(first_seed_all_gates_pass=True,failed_checks=[])
        terminal=dict(exit_code=0)
        base=[selection,verified,safety,independent,terminal]
        require_first_pass(*base)
        mutations=[(0,lambda x:x.update(selected=None)),(0,lambda x:x['results']['B3_boundary'].update({'pass':False})),
            (0,lambda x:x['expanded_checks'].update({'pass':False})),(1,lambda x:x.update(bounded_diversity_training_verified=False)),
            (2,lambda x:x['checks'].update(diversity=False)),(3,lambda x:x.update(failed_checks=['failure'])),
            (3,lambda x:x.update(first_seed_all_gates_pass=False)),(4,lambda x:x.update(exit_code=1))]
        for i,change in mutations:
            example=copy.deepcopy(base);change(example[i])
            with self.assertRaises(RuntimeError):require_first_pass(*example)

if __name__=='__main__':unittest.main()
