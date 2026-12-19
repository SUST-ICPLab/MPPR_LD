"""Second registered seed after all first-seed gates, without opening audit.

Train the historical repair07 B3 same-side intensity control anew; map only its
native tensors into the larger zero-extra-head inference schema. First-seed
records and the original candidate implementation remain immutable.
"""
import argparse
import copy
import json
from pathlib import Path
import shutil
import sys
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch
import repair_conditioned_residual_trial as candidate
import repair_separated_trial as control
import repair_generated_trial as generated
import repair_geometry_trial as geometry
from repair_decoder_trial import protocol, private_path, torch_read, tail_model, gates
from repair_gated_trial import expanded_gates
from server_diagnosis import dump, sha

SEED = 20260921
FIRST = 20260920


def fresh_json(path, value):
    if path.exists():
        raise RuntimeError('Refusing record overwrite: '+path.name)
    dump(path, value)


def map_control_state(original, template):
    if set(original) != {'weight', 'bias'} or not {'intensity.weight', 'intensity.bias'} <= set(template):
        raise ValueError('Control schema mismatch')
    result = {k: torch.zeros_like(v) for k, v in template.items()}
    for k, value in original.items():
        if value.shape != result['intensity.'+k].shape or not torch.isfinite(value).all():
            raise ValueError('Invalid control tensor')
        result['intensity.'+k] = value.detach().clone()
    return result


def first_evidence(a):
    candidate.install(a.trial)
    paths = [a.trial/n for n in ['PROTOCOL.json', 'SELECTION.json', 'VERIFICATION.json',
             'SUPPLEMENTAL_SAFETY.json', 'B3_boundary_seed20260920/head.pt']]
    paths += [a.first_audit, a.first_exit]
    selection, verified, safety = [json.loads(p.read_text()) for p in paths[1:4]]
    independent = json.loads(a.first_audit.read_text())
    if (selection['seed'] != FIRST or selection['selected'] != 'B3_boundary'
            or not selection['results']['B3_boundary']['pass'] or not selection['expanded_checks']['pass']
            or not verified['records_verified'] or not verified['engineering_screen_pass']
            or not all(safety['checks'].values()) or safety['seed'] != FIRST
            or not independent['first_seed_all_gates_pass'] or independent['failed_checks']
            or independent['protocol_sha256'] != sha(paths[0])
            or json.loads(a.first_exit.read_text())['exit_code'] != 0):
        raise RuntimeError('All first-seed checks and independent audit required')
    if selection['protocol_sha256'] != sha(paths[0]) or verified['protocol_sha256'] != sha(paths[0]):
        raise RuntimeError('First-seed evidence identity changed')
    return {str(p.resolve()):sha(p) for p in paths}


def register(a):
    private_path(a.trial); private_path(a.control_trial)
    evidence = first_evidence(a); spec = protocol(a.trial)
    prior = protocol(a.control_reference)
    if SEED not in spec['training_seeds'] or prior['splits'] != spec['splits']:
        raise RuntimeError('Seed or control scope not registered')
    prior_head = torch_read(a.control_reference/f'B3_boundary_seed{FIRST}/head.pt')
    current = torch_read(a.trial/f'B1_original_seed{FIRST}/head.pt')
    if (prior_head['protocol_sha256'] != sha(a.control_reference/'PROTOCOL.json')
            or current['protocol_sha256'] != sha(a.trial/'PROTOCOL.json')
            or sha(a.control_reference/f'B3_boundary_seed{FIRST}/head.pt') != spec['control_reuse']['source_head_sha256']):
        raise RuntimeError('Historical control identity mismatch')
    mapped = map_control_state(prior_head['delta_state'], current['delta_state'])
    if any(not torch.equal(v, current['delta_state'][k]) for k,v in mapped.items()):
        raise RuntimeError('Historical control is not the specified repair07 B3')
    for name in [f'B1_original_seed{SEED}',f'B3_boundary_seed{SEED}',f'evaluation_tune_seed{SEED}']:
        if (a.trial/name).exists(): raise RuntimeError('Second seed already started')
    if a.control_trial.exists(): raise RuntimeError('Control directory already exists')
    registry = {
        'status':'REGISTERED_BEFORE_SECOND_SEED_TRAINING', 'seed':SEED, 'first_seed':FIRST,
        'protocol_sha256':sha(a.trial/'PROTOCOL.json'), 'first_evidence_sha256':evidence,
        'implementation_sha256':sha(Path(__file__)),
        'pipeline_sha256':sha(Path(__file__).parent.parent/'run_conditioned_residual_replication.sh'),
        'candidate_implementation_hashes':candidate.implementation_hashes(),
        'control_reference_protocol_sha256':sha(a.control_reference/'PROTOCOL.json'),
        'control_reference_head_sha256':sha(a.control_reference/f'B3_boundary_seed{FIRST}/head.pt'),
        'control_reference':str(a.control_reference.resolve()), 'control_trial':str(a.control_trial.resolve()),
        'control_training':'Exact repair07 B3 implementation: paired original AE plus boundary L1, generated outer L1 plus SAME-SIDE width3/5 normalized residual means; 1352 zero parameters, original global clip1, 192 updates.',
        'candidate_training':'Unchanged repair17 implementation, 4056 zero coefficients, fixed input transforms, isolated actual paired objective, separate block clipping, 192 updates. Only training seed/order changes.',
        'control_mapping':'Exact intensity tensors; every transport and paired residual tensor zero. Native inference mapping checked on4fit x paired/generated0/generated1.',
        'first_control_tensor_mapping_exact':True,
        'unchanged_acceptance':{'original':spec['engineering_screen_not_clinical_margin'], 'expanded':spec['expanded_acceptance'],
            'supplemental':json.loads((a.trial/'SUPPLEMENTAL_SAFETY_PROTOCOL.json').read_text())},
        'selection_rule':'Both seeds must individually pass original, expanded and supplemental gates. Keep first-seed selection unchanged. No checkpoint/seed cherry-picking. Audit remains closed pending separate registration.',
        'control_description_clarification':'Inherited nested generated_control prose describes earlier mixed neighborhoods. Actual first-seed control is repair07 B3, proved by checkpoint hash and exact tensor mapping; replication uses same-side losses. No old protocol/result is rewritten.',
        'audit_access':False, 'formal_model_replaced':False}
    fresh_json(a.trial/'SECOND_SEED_PROTOCOL.json',registry)
    a.control_trial.mkdir()
    control_spec = copy.deepcopy(prior)
    control_spec.update(status='REGISTERED_MATCHING_REPAIR07_CONTROL_REPLICATION',
        replication_seed=SEED, replication_protocol_sha256=sha(a.trial/'SECOND_SEED_PROTOCOL.json'),
        reference_protocol_sha256=sha(a.control_reference/'PROTOCOL.json'))
    fresh_json(a.control_trial/'PROTOCOL.json',control_spec)
    for name in ['CACHE_COMPLETE.json','GENERATED_CACHE_COMPLETE.json']:
        record=json.loads((a.control_reference/name).read_text())
        if record['protocol_sha256'] != sha(a.control_reference/'PROTOCOL.json'): raise RuntimeError('Control cache identity changed')
        record['protocol_sha256']=sha(a.control_trial/'PROTOCOL.json')
        fresh_json(a.control_trial/name,record)
    print('SECOND_SEED_REGISTERED; audit remains closed',flush=True)


def check_registry(a):
    candidate.install(a.trial)
    reg=json.loads((a.trial/'SECOND_SEED_PROTOCOL.json').read_text())
    if (reg['implementation_sha256'] != sha(Path(__file__))
            or reg['pipeline_sha256'] != sha(Path(__file__).parent.parent/'run_conditioned_residual_replication.sh')
            or reg['protocol_sha256'] != sha(a.trial/'PROTOCOL.json')
            or reg['candidate_implementation_hashes'] != candidate.implementation_hashes()
            or reg['control_trial'] != str(a.control_trial.resolve())):
        raise RuntimeError('Replication implementation/identity changed')
    for p,digest in reg['first_evidence_sha256'].items():
        if sha(Path(p)) != digest: raise RuntimeError('First-seed evidence changed')
    return reg


def map_control(a):
    check_registry(a); candidate.shared.setup()
    source=a.control_trial/f'B3_boundary_seed{SEED}'
    ck=torch_read(source/'head.pt');done=json.loads((source/'TRAIN_COMPLETE.json').read_text())
    if (ck['seed'] != SEED or ck['arm'] != 'B3_boundary' or ck['protocol_sha256'] != sha(a.control_trial/'PROTOCOL.json')
            or done['head_sha256'] != sha(source/'head.pt') or done['updates'] != 192 or done['head_parameters'] != 1352):
        raise RuntimeError('New matching control incomplete')
    spec=protocol(a.trial); frame=pd.read_csv(source/'TRAIN_LOG.csv',dtype={'source':str})
    rng=np.random.default_rng(SEED);expected=[]
    for epoch in range(spec['epochs']): expected.extend((s,epoch%2) for s in rng.permutation(spec['splits']['fit']).tolist())
    if list(zip(frame.source,frame.variant)) != expected or frame.step.tolist() != list(range(1,193)):
        raise RuntimeError('Control source/variant order differs')
    ae=candidate.shared.base_model(a);head=tail_model(ae);del ae
    geometry.install(None);old_model=geometry.GeometryAdapter(head).eval()
    old_model.delta.load_state_dict(ck['delta_state'])
    native=candidate.PairedIntensityAdapter(head).eval()
    mapped=map_control_state(ck['delta_state'],native.delta.state_dict());native.delta.load_state_dict(mapped)
    candidate.install(a.trial);records=generated.cache_records(a);maximum=0.
    with torch.no_grad():
        for src in spec['splits']['fit'][:4]:
            item=candidate.shared.cache_item(spec,src,'fit');gate=candidate.transport.transport_gate(item)
            gen=generated.generated_item(a,spec,src,records)
            for purpose,feature in [('paired',item['features']),('generated',gen['features'][0]),('generated',gen['features'][1])]:
                f=feature[None].cuda();before=old_model(f,gate);after=native(f,gate,purpose=purpose)
                maximum=max(maximum,float(abs(before-after).max()))
    if maximum != 0: raise RuntimeError('Control native mapping not exact')
    dest=a.trial/f'B1_original_seed{SEED}';dest.mkdir(exist_ok=False)
    mapped={k:v.cpu() for k,v in mapped.items()}
    result=dict(ck,delta_state=mapped,arm='B1_original',protocol_sha256=sha(a.trial/'PROTOCOL.json'),
        source_checkpoint_sha256=sha(source/'head.pt'),replication_protocol_sha256=sha(a.trial/'SECOND_SEED_PROTOCOL.json'))
    torch.save(result,dest/'head.pt');shutil.copyfile(source/'TRAIN_LOG.csv',dest/'TRAIN_LOG.csv')
    done.update(head_sha256=sha(dest/'head.pt'),head_parameters=4056,historically_optimized_parameters=1352,
        new_optimizer_updates=192,reused_control=False,source_checkpoint_sha256=sha(source/'head.pt'),
        native_mapping_maxabs=maximum,generated_cache_manifest_sha256=sha(a.trial/'GENERATED_CACHE_COMPLETE.json'))
    fresh_json(dest/'TRAIN_COMPLETE.json',done)
    fresh_json(a.trial/'SECOND_SEED_CONTROL_PARITY.json',dict(status='PASS_NEW_MATCHED_CONTROL_NATIVE_MAPPING',
        seed=SEED,fit_sources=4,purposes=['paired','generated0','generated1'],maxabs=maximum,
        source_head_sha256=sha(source/'head.pt'),mapped_head_sha256=sha(dest/'head.pt'),
        replication_protocol_sha256=sha(a.trial/'SECOND_SEED_PROTOCOL.json')))


def select(a):
    check_registry(a);folder=a.trial/f'evaluation_tune_seed{SEED}'
    complete=json.loads((folder/'COMPLETE.json').read_text())
    if complete['seed'] != SEED or complete['protocol_sha256'] != sha(a.trial/'PROTOCOL.json'):
        raise RuntimeError('Second-seed evaluation identity mismatch')
    pair=pd.read_csv(folder/'PAIRED_CASES.csv',dtype={'source':str})
    gen=pd.read_csv(folder/'GENERATED_CASES.csv',dtype={'source':str})
    original=gates(pair,gen,'B3_boundary');expanded=expanded_gates(pair,gen)
    fresh_json(a.trial/f'SELECTION_SEED{SEED}.json',dict(status='SECOND_SEED_PRIMARY_SCREEN_COMPLETE',
        seed=SEED,split='tune',protocol_sha256=sha(a.trial/'PROTOCOL.json'),
        replication_protocol_sha256=sha(a.trial/'SECOND_SEED_PROTOCOL.json'),
        results={'B3_boundary':original},expanded_checks=expanded,
        pass_primary=original['pass'] and expanded['pass'],audit_access=False))


def finalize(a):
    check_registry(a)
    selected=json.loads((a.trial/f'SELECTION_SEED{SEED}.json').read_text())
    verified=json.loads((a.trial/f'VERIFICATION_SEED{SEED}.json').read_text())
    safety=json.loads((a.trial/f'SUPPLEMENTAL_SAFETY_SEED{SEED}.json').read_text())
    parity=json.loads((a.trial/'SECOND_SEED_CONTROL_PARITY.json').read_text())
    if not verified['records_verified'] or parity['maxabs'] != 0 or safety['seed'] != SEED:
        raise RuntimeError('Second-seed records incomplete')
    checks={**selected['results']['B3_boundary']['checks'],**selected['expanded_checks']['checks'],**safety['checks']}
    failed=[k for k,v in checks.items() if not v]
    fresh_json(a.trial/'SECOND_SEED_COMPLETE.json',dict(status='SECOND_SEED_ALL_GATES_PASS_PENDING_INDEPENDENT_AUDIT' if not failed else 'SECOND_SEED_FAILED_NO_AUDIT',
        seed=SEED,checks=checks,failed_checks=failed,all_gates_pass=not failed,
        protocol_sha256=sha(a.trial/'PROTOCOL.json'),replication_protocol_sha256=sha(a.trial/'SECOND_SEED_PROTOCOL.json'),
        evidence_sha256={n:sha(a.trial/n) for n in [f'SELECTION_SEED{SEED}.json',f'VERIFICATION_SEED{SEED}.json',f'SUPPLEMENTAL_SAFETY_SEED{SEED}.json','SECOND_SEED_CONTROL_PARITY.json']},
        audit_access=False,formal_model_replaced=False,full_goal_achieved=False))
    print(json.dumps({'second_seed_all_gates_pass':not failed,'failed':failed}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['register','map-control','select','finalize'])
    for name in ['asset-root','trial','control-trial']:
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ['control-reference','first-audit','first-exit']:
        parser.add_argument('--'+name,type=Path)
    args=parser.parse_args()
    {'register':register,'map-control':map_control,'select':select,'finalize':finalize}[args.mode](args)
