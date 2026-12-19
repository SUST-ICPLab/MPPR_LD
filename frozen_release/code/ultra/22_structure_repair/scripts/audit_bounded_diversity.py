"""Register and score a single closed adaptation audit for both repair19 seeds.

No fitting, checkpoint selection or relaxed thresholds. Audit cases were in
historical pretraining; this is not an independent patient-cohort validation.
"""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import replicate_bounded_diversity as replication
from types import SimpleNamespace
import repair_bounded_diversity_trial as candidate
from repair_decoder_trial import protocol, gates, private_path
from repair_gated_trial import expanded_gates
from server_diagnosis import sha

SEEDS=(20260920,20260921)


def require_second_pass(second,independent,terminal,protocol_digest):
    if (not second['all_gates_pass'] or second['failed_checks']
            or second['seed']!=SEEDS[1] or second['protocol_sha256']!=protocol_digest
            or not independent['second_seed_all_gates_pass'] or independent['failed_checks']
            or independent['seed']!=SEEDS[1] or independent['protocol_sha256']!=protocol_digest
            or terminal['exit_code']!=0):
        raise RuntimeError('Second-seed complete independent pass required before audit')


def register(a):
    private_path(a.trial);replication.check(SimpleNamespace(trial=a.trial,seed=replication.SECOND))
    spec=protocol(a.trial)
    second=json.loads((a.trial/'SECOND_SEED_COMPLETE.json').read_text())
    independent=json.loads(a.second_independent.read_text())
    require_second_pass(second,independent,json.loads(a.second_exit.read_text()),sha(a.trial/'PROTOCOL.json'))
    groups={k:set(spec['splits'][k]) for k in ['fit','tune','audit']}
    if [len(groups[k]) for k in ['fit','tune','audit']]!=[32,12,12]:raise RuntimeError('Scope changed')
    if any(groups[x]&groups[y] for x,y in [('fit','tune'),('fit','audit'),('tune','audit')]):
        raise RuntimeError('Split overlap')
    if list(a.trial.glob('evaluation_audit_seed*')):raise RuntimeError('Audit already opened; do not repeat registration')
    evidence={}
    for seed in SEEDS:
        suffix='' if seed==SEEDS[0] else f'_SEED{seed}'
        verification=json.loads((a.trial/f'VERIFICATION{suffix}.json').read_text())
        safety=json.loads((a.trial/f'SUPPLEMENTAL_SAFETY{suffix}.json').read_text())
        if not verification['records_verified'] or not verification['engineering_screen_pass'] or not verification['bounded_diversity_training_verified'] or not all(safety['checks'].values()):
            raise RuntimeError('Both seeds must pass all checks')
        for n in [f'VERIFICATION{suffix}.json',f'SUPPLEMENTAL_SAFETY{suffix}.json',
                  f'B1_original_seed{seed}/head.pt',f'B3_boundary_seed{seed}/head.pt']:
            evidence[str((a.trial/n).resolve())]=sha(a.trial/n)
    for p in [a.second_independent,a.second_exit,a.trial/'SECOND_SEED_COMPLETE.json',a.trial/'SECOND_SEED_PROTOCOL.json']:
        evidence[str(p.resolve())]=sha(p)
    reg={'status':'REGISTERED_BEFORE_CLOSED_AUDIT_IMAGES',
        'protocol_sha256':sha(a.trial/'PROTOCOL.json'),'implementation_sha256':sha(Path(__file__)),
        'pipeline_sha256':sha(Path(__file__).parent.parent/'run_bounded_diversity_audit.sh'),
        'candidate_implementation_hashes':candidate.implementation_hashes(),
        'replication_protocol_sha256':sha(a.trial/'SECOND_SEED_PROTOCOL.json'),
        'required_evidence_sha256':evidence,'seeds':list(SEEDS),'primary_seed':SEEDS[0],
        'audit_sources':spec['splits']['audit'],'n_sources':12,
        'scope':'Same closed adaptation audit selected before repair training, disjoint from32fit/12tune. All were in historical model training; not independent pretraining or clinical generalization.',
        'original_acceptance':spec['engineering_screen_not_clinical_margin'],
        'expanded_acceptance':spec['expanded_acceptance'],
        'supplemental_acceptance':json.loads((a.trial/'SUPPLEMENTAL_SAFETY_PROTOCOL.json').read_text()),
        'tail_reference':'For each metric fix its audit-B0 p90, shared by both candidate seeds; use original worst-value and exceedance-count checks. No candidate-derived threshold.',
        'decision':'Each seed must pass all original, expanded and supplemental checks. Primary inference seed fixed20260920 before opening audit. No seed substitution, best checkpoint or audit-driven fitting.',
        'optimizer_updates':0,'formal_model_replaced':False}
    replication.fresh(a.trial/'CLOSED_AUDIT_PROTOCOL.json',reg)
    print('CLOSED_AUDIT_REGISTERED_FOR_BOTH_SEEDS',flush=True)


def check(a):
    replication.check(SimpleNamespace(trial=a.trial,seed=replication.SECOND));candidate.install(a.trial)
    reg=json.loads((a.trial/'CLOSED_AUDIT_PROTOCOL.json').read_text())
    expected={'protocol_sha256':sha(a.trial/'PROTOCOL.json'),'implementation_sha256':sha(Path(__file__)),
        'pipeline_sha256':sha(Path(__file__).parent.parent/'run_bounded_diversity_audit.sh'),
        'candidate_implementation_hashes':candidate.implementation_hashes()}
    if any(reg[k]!=v for k,v in expected.items()):raise RuntimeError('Registered audit implementation changed')
    for path,digest in reg['required_evidence_sha256'].items():
        if sha(Path(path))!=digest:raise RuntimeError('Evidence/checkpoint changed after audit registration')
    return reg


def score(a):
    reg=check(a)
    if a.seed not in SEEDS:raise RuntimeError('Unregistered audit seed')
    folder=a.trial/f'evaluation_audit_seed{a.seed}'
    complete=json.loads((folder/'COMPLETE.json').read_text())
    verified=json.loads((a.trial/f'AUDIT_VERIFICATION_SEED{a.seed}.json').read_text())
    safety=json.loads((a.trial/f'AUDIT_SUPPLEMENTAL_SAFETY_SEED{a.seed}.json').read_text())
    if (complete['seed']!=a.seed or complete['sources']!=12 or complete['protocol_sha256']!=reg['protocol_sha256']
            or not verified['records_verified'] or not verified['bounded_diversity_training_verified'] or verified['split']!='audit' or verified['seed']!=a.seed
            or safety['split']!='audit' or safety['seed']!=a.seed or safety['n_sources']!=12):
        raise RuntimeError('Incomplete or misidentified audit records')
    pair=pd.read_csv(folder/'PAIRED_CASES.csv',dtype={'source':str})
    gen=pd.read_csv(folder/'GENERATED_CASES.csv',dtype={'source':str})
    for frame in [pair,gen]:
        for arm in ['B0','B1_original','B3_boundary']:
            part=frame[frame.arm==arm]
            if len(part)!=12 or set(part.source)!=set(reg['audit_sources']):raise RuntimeError('Audit source mismatch')
    original=gates(pair,gen,'B3_boundary');expanded=expanded_gates(pair,gen)
    checks={**original['checks'],**expanded['checks'],**safety['checks']}
    failed=[k for k,v in checks.items() if not v]
    replication.fresh(a.trial/f'AUDIT_SELECTION_SEED{a.seed}.json',{
        'status':'AUDIT_SEED_ALL_GATES_PASS' if not failed else 'AUDIT_SEED_FAILED',
        'seed':a.seed,'split':'audit','n_sources':12,'results':{'B3_boundary':original},
        'expanded_checks':expanded,'supplemental_checks':safety['checks'],
        'all_gates_pass':not failed,'failed_checks':failed,
        'protocol_sha256':reg['protocol_sha256'],'audit_protocol_sha256':sha(a.trial/'CLOSED_AUDIT_PROTOCOL.json'),
        'evidence_sha256':{n:sha(a.trial/n) for n in [f'AUDIT_VERIFICATION_SEED{a.seed}.json',f'AUDIT_SUPPLEMENTAL_SAFETY_SEED{a.seed}.json']},
        'formal_model_replaced':False})
    print(json.dumps({'audit_seed':a.seed,'all_gates_pass':not failed,'failed_checks':failed}),flush=True)


def finalize(a):
    reg=check(a);records={str(seed):json.loads((a.trial/f'AUDIT_SELECTION_SEED{seed}.json').read_text()) for seed in SEEDS}
    for name in ['PAIRED_CASES.csv','GENERATED_CASES.csv']:
        frames=[pd.read_csv(a.trial/f'evaluation_audit_seed{seed}'/name,dtype={'source':str}) for seed in SEEDS]
        baseline=[f[f.arm=='B0'].set_index('source').sort_index().select_dtypes(include='number').to_numpy() for f in frames]
        if not np.array_equal(*baseline):raise RuntimeError('Audit B0 reference changed across seeds')
    passed=all(r['all_gates_pass'] for r in records.values())
    replication.fresh(a.trial/'CLOSED_AUDIT_COMPLETE.json',{
        'status':'CLOSED_AUDIT_BOTH_SEEDS_PASS_PENDING_INDEPENDENT_CHECK_AND_INTEGRATION' if passed else 'CLOSED_AUDIT_FAILED_NO_PROMOTION',
        'all_gates_pass':passed,'n_sources':12,'seeds':list(SEEDS),'primary_seed':reg['primary_seed'],
        'failed_checks_by_seed':{s:r['failed_checks'] for s,r in records.items()},
        'baseline_reference_exact_across_seeds':True,
        'protocol_sha256':reg['protocol_sha256'],'audit_protocol_sha256':sha(a.trial/'CLOSED_AUDIT_PROTOCOL.json'),
        'selection_sha256':{str(s):sha(a.trial/f'AUDIT_SELECTION_SEED{s}.json') for s in SEEDS},
        'formal_model_replaced':False,'full_goal_achieved':False,'limits':reg['scope']})
    print(json.dumps({'audit_both_seeds_pass':passed}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['register','check','score','finalize'])
    for name in ['trial']:parser.add_argument('--'+name,type=Path,required=True)
    for name in ['second-independent','second-exit']:parser.add_argument('--'+name,type=Path)
    parser.add_argument('--seed',type=int)
    args=parser.parse_args();globals()[args.mode](args)
