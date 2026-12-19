"""Second trial19 seed only after every first-seed gate and independent audit.

Reuse the already verified seed21 repair07 control copied during preparation.
No new control fitting, warm start, threshold change or audit image access.
"""
import argparse,json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import pandas as pd
import torch
import repair_bounded_diversity_trial as candidate
from repair_decoder_trial import protocol,torch_read,gates
from repair_gated_trial import expanded_gates
from server_diagnosis import dump,sha

FIRST=20260920
SECOND=20260921


def require_first_pass(selection,verified,safety,independent,terminal):
    if (selection['seed']!=FIRST or selection['selected']!='B3_boundary'
            or not selection['results']['B3_boundary']['pass'] or not selection['expanded_checks']['pass']
            or not verified['records_verified'] or not verified['engineering_screen_pass']
            or not verified['bounded_diversity_training_verified']
            or safety['seed']!=FIRST or not all(safety['checks'].values())
            or not independent['first_seed_all_gates_pass'] or independent['failed_checks']
            or terminal['exit_code']!=0):
        raise RuntimeError('Every first-seed gate and completed independent audit must pass')


def fresh(path,value):
    if path.exists():raise RuntimeError('Refusing overwrite: '+path.name)
    dump(path,value)


def register(a):
    candidate.install(a.trial);spec=protocol(a.trial)
    paths=[a.trial/n for n in ['PROTOCOL.json','SELECTION.json','VERIFICATION.json','SUPPLEMENTAL_SAFETY.json',
        'B3_boundary_seed20260920/head.pt','B1_original_seed20260921/head.pt','B1_original_seed20260921/TRAIN_COMPLETE.json']]
    paths += [a.first_audit,a.first_exit]
    selection,verified,safety=[json.loads(p.read_text()) for p in paths[1:4]]
    independent=json.loads(a.first_audit.read_text());terminal=json.loads(a.first_exit.read_text())
    require_first_pass(selection,verified,safety,independent,terminal)
    if (selection['protocol_sha256']!=sha(paths[0]) or verified['protocol_sha256']!=sha(paths[0])
            or independent['protocol_sha256']!=sha(paths[0])
            or safety['supplemental_protocol_sha256']!=sha(a.trial/'SUPPLEMENTAL_SAFETY_PROTOCOL.json')):
        raise RuntimeError('Evidence identity mismatch')
    if SECOND not in spec['training_seeds'] or (a.trial/f'B3_boundary_seed{SECOND}').exists() or (a.trial/f'evaluation_tune_seed{SECOND}').exists():
        raise RuntimeError('Unregistered or already started second seed')
    source=a.previous_trial/f'B1_original_seed{SECOND}/head.pt';old=torch_read(source)
    current=torch_read(a.trial/f'B1_original_seed{SECOND}/head.pt')
    done=json.loads((a.trial/f'B1_original_seed{SECOND}/TRAIN_COMPLETE.json').read_text())
    if (current['reused_from_head_sha256']!=sha(source) or current['protocol_sha256']!=sha(paths[0])
            or done['head_sha256']!=sha(a.trial/f'B1_original_seed{SECOND}/head.pt')
            or done['updates']!=192 or done['new_optimizer_updates']!=0
            or set(current['delta_state'])!=set(old['delta_state'])
            or any(not torch.equal(value,old['delta_state'][key]) for key,value in current['delta_state'].items())):
        raise RuntimeError('Matching control reuse is not exact')
    if any(torch.count_nonzero(v) for k,v in current['delta_state'].items() if not k.startswith('intensity.')):
        raise RuntimeError('Control extra heads nonzero')
    if (a.trial/'CLOSED_AUDIT_PROTOCOL.json').exists() or list(a.trial.glob('evaluation_audit_seed*')):
        raise RuntimeError('Audit must remain closed')
    paths += [source,a.previous_trial/'PROTOCOL.json']
    fresh(a.trial/'SECOND_SEED_PROTOCOL.json',dict(status='REGISTERED_BEFORE_SECOND_BOUNDED_DIVERSITY_SEED',
        seed=SECOND,first_seed=FIRST,protocol_sha256=sha(paths[0]),
        required_evidence_sha256={str(p.resolve()):sha(p) for p in paths},
        implementation_sha256=sha(Path(__file__)),candidate_implementation_hashes=candidate.implementation_hashes(),
        pipeline_sha256=sha(Path(__file__).parent.parent/'run_bounded_diversity_replication.sh'),
        control_reuse='Exact seed21 repair07 B3 control already trained192updates and verified in17, copied via18 in19 prepare; zero new fitting.',
        candidate_training='Same19 rule, fixed matrices and192updates from all-zero initialization; change only registered seed/source order.',
        selection='Each seed must pass every original/expanded/supplemental gate; preserve first selection. No seed/checkpoint substitution.',
        audit_access=False,formal_model_replaced=False))


def check(a):
    candidate.install(a.trial);reg=json.loads((a.trial/'SECOND_SEED_PROTOCOL.json').read_text())
    if (a.seed!=SECOND or reg['seed']!=SECOND or reg['protocol_sha256']!=sha(a.trial/'PROTOCOL.json')
            or reg['implementation_sha256']!=sha(Path(__file__))
            or reg['pipeline_sha256']!=sha(Path(__file__).parent.parent/'run_bounded_diversity_replication.sh')
            or reg['candidate_implementation_hashes']!=candidate.implementation_hashes()):
        raise RuntimeError('Second-seed registration changed')
    for path,digest in reg['required_evidence_sha256'].items():
        if sha(Path(path))!=digest:raise RuntimeError('Required evidence changed')
    return reg


def score(a):
    check(a);folder=a.trial/f'evaluation_tune_seed{SECOND}'
    complete=json.loads((folder/'COMPLETE.json').read_text())
    if complete['protocol_sha256']!=sha(a.trial/'PROTOCOL.json') or complete['seed']!=SECOND:raise RuntimeError('Evaluation identity differs')
    pair=pd.read_csv(folder/'PAIRED_CASES.csv',dtype={'source':str});gen=pd.read_csv(folder/'GENERATED_CASES.csv',dtype={'source':str})
    primary=gates(pair,gen,'B3_boundary');expanded=expanded_gates(pair,gen)
    fresh(a.trial/f'SELECTION_SEED{SECOND}.json',dict(status='SECOND_SEED_PRIMARY_SCREEN_COMPLETE',seed=SECOND,split='tune',
        protocol_sha256=sha(a.trial/'PROTOCOL.json'),replication_protocol_sha256=sha(a.trial/'SECOND_SEED_PROTOCOL.json'),
        results={'B3_boundary':primary},expanded_checks=expanded,pass_primary=primary['pass'] and expanded['pass'],audit_access=False))


def finish(a):
    check(a)
    selection=json.loads((a.trial/f'SELECTION_SEED{SECOND}.json').read_text())
    verified=json.loads((a.trial/f'VERIFICATION_SEED{SECOND}.json').read_text())
    safety=json.loads((a.trial/f'SUPPLEMENTAL_SAFETY_SEED{SECOND}.json').read_text())
    if not verified['records_verified'] or not verified['bounded_diversity_training_verified']:raise RuntimeError('Verification incomplete')
    checks={**selection['results']['B3_boundary']['checks'],**selection['expanded_checks']['checks'],**safety['checks']}
    failed=[k for k,v in checks.items() if not v]
    fresh(a.trial/'SECOND_SEED_COMPLETE.json',dict(status='SECOND_SEED_FULL_SCREEN_COMPLETE',seed=SECOND,
        all_gates_pass=not failed,failed_checks=failed,protocol_sha256=sha(a.trial/'PROTOCOL.json'),
        replication_protocol_sha256=sha(a.trial/'SECOND_SEED_PROTOCOL.json'),
        audit_access=False,formal_model_replaced=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['register','train','evaluate','score','finish'])
    for name in ['asset-root','trial']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['previous-trial','first-audit','first-exit']:p.add_argument('--'+name,type=Path)
    p.add_argument('--seed',type=int,default=SECOND);a=p.parse_args()
    if a.mode in ['register','score','finish']:globals()[a.mode](a)
    elif a.mode=='train':check(a);candidate.train(a)
    else:
        check(a);a.split='tune'
        from evaluate_conditioned_residual import evaluate
        evaluate(a)
