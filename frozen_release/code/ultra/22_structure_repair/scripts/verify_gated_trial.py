"""Verify completed conditional-adapter runs against original and expanded gates."""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from server_diagnosis import dump,sha
from repair_decoder_trial import protocol,gates,torch_read,private_path
from repair_gated_trial import expanded_gates


def run(a):
    spec=protocol(a.trial);private_path(a.trial)
    if a.out.exists():raise RuntimeError('Refusing verification overwrite')
    if 'supervised_transport_implementation_sha256' in spec:
        if sha(Path(__file__).with_name('repair_supervised_transport_trial.py'))!=spec['supervised_transport_implementation_sha256']:
            raise RuntimeError('Displacement supervision implementation changed')
        displacement_smoke=json.loads((a.trial/'DISPLACEMENT_SMOKE.json').read_text())
        if displacement_smoke['status']!='PASS' or displacement_smoke['fit_sources']!=4 or displacement_smoke['optimizer_updates']!=0 or displacement_smoke['protocol_sha256']!=sha(a.trial/'PROTOCOL.json'):
            raise RuntimeError('Displacement supervision smoke missing')
        if len(displacement_smoke['values'])!=8 or any(not np.isfinite(x['gradient_norm']) or x['gradient_norm']<=0 for x in displacement_smoke['values']):
            raise RuntimeError('Displacement supervision gradient invalid')
    if sha(Path(__file__).with_name('repair_gated_trial.py'))!=spec['implementation_sha256']:raise RuntimeError('Trial implementation changed')
    if 'sideaware_implementation_sha256' in spec and sha(Path(__file__).with_name('repair_sideaware_trial.py'))!=spec['sideaware_implementation_sha256']:
        raise RuntimeError('Side-aware implementation changed')
    if 'gradient_implementation_sha256' in spec and sha(Path(__file__).with_name('repair_gradient_trial.py'))!=spec['gradient_implementation_sha256']:
        raise RuntimeError('Paired derivative implementation changed')
    if 'geometry_implementation_sha256' in spec and sha(Path(__file__).with_name('repair_geometry_trial.py'))!=spec['geometry_implementation_sha256']:
        raise RuntimeError('Geometry implementation changed')
    if 'generated_implementation_sha256' in spec and sha(Path(__file__).with_name('repair_generated_trial.py'))!=spec['generated_implementation_sha256']:
        raise RuntimeError('Generated-branch implementation changed')
    if 'separated_implementation_sha256' in spec and sha(Path(__file__).with_name('repair_separated_trial.py'))!=spec['separated_implementation_sha256']:
        raise RuntimeError('Separated-loss implementation changed')
    if 'moment_implementation_sha256' in spec:
        if sha(Path(__file__).with_name('repair_moment_trial.py'))!=spec['moment_implementation_sha256'] or sha(Path(__file__).with_name('diagnose_spatial_moments.py'))!=spec['moment_operator_sha256']:
            raise RuntimeError('Spatial moment implementation changed')
    if 'transport_implementation_sha256' in spec:
        if sha(Path(__file__).with_name('repair_transport_trial.py'))!=spec['transport_implementation_sha256'] or sha(Path(__file__).with_name('diagnose_edge_position.py'))!=spec['normal_helper_sha256']:
            raise RuntimeError('Transport implementation changed')
        parity=json.loads((a.trial/'TRANSPORT_CONTROL_PARITY.json').read_text())
        if parity['protocol_sha256']!=sha(a.trial/'PROTOCOL.json') or parity['fit_sources']!=4 or parity['maxabs']!=0:
            raise RuntimeError('Transport control parity missing')
    if 'nonlinear_implementation_sha256' in spec:
        if sha(Path(__file__).with_name('repair_nonlinear_trial.py'))!=spec['nonlinear_implementation_sha256']:
            raise RuntimeError('Nonlinear implementation changed')
        parity=json.loads((a.trial/'NONLINEAR_CONTROL_PARITY.json').read_text())
        if parity['protocol_sha256']!=sha(a.trial/'PROTOCOL.json') or parity['fit_sources']!=4 or parity['maxabs']>1e-6:
            raise RuntimeError('Nonlinear control mapping not verified')
    if sha(Path(__file__).with_name('independent_boundary_metrics.py'))!=spec['expanded_acceptance']['independent_boundary_implementation_sha256']:
        raise RuntimeError('Evaluation operator changed')
    result={'status':'VERIFIED_RECORDS_NOT_FULL_REPAIR_SUCCESS','protocol_sha256':sha(a.trial/'PROTOCOL.json'),
        'split':a.split,'seed':a.seed,'claim_boundary':'No gold anatomical boundaries, independent full-pipeline cohort, or clinical assessment are established by this file.'}
    out=a.trial/f'evaluation_{a.split}_seed{a.seed}'
    complete=json.loads((out/'COMPLETE.json').read_text());invariants=json.loads((out/'LATENT_INVARIANTS.json').read_text())
    if complete['sources']!=len(spec['splits'][a.split]) or complete['seed']!=a.seed:raise RuntimeError('Evaluation identity mismatch')
    pair=pd.read_csv(out/'PAIRED_CASES.csv',dtype={'source':str});gen=pd.read_csv(out/'GENERATED_CASES.csv',dtype={'source':str})
    for frame in [pair,gen]:
        for arm in ['B0','B1_original','B3_boundary']:
            part=frame[frame.arm==arm]
            if set(part.source)!=set(spec['splits'][a.split]) or part.source.duplicated().any():raise RuntimeError('Evaluation source mismatch')
            if not np.isfinite(part.select_dtypes(include='number').to_numpy()).all():raise RuntimeError('Invalid metrics')
    protection=pd.read_csv(out/'PROTECTION_CASES.csv',dtype={'source':str})
    if len(protection)!=2*len(spec['splits'][a.split]) or not protection.protected_exact.eq(True).all():raise RuntimeError('Protection check missing')
    if invariants['q_blockmean_maxabs']>1e-5 or invariants['low_preservation_maxabs']>1e-5:raise RuntimeError('Latent invariants failed')
    orders=[];training={}
    for arm in ['B1_original','B3_boundary']:
        directory=a.trial/f'{arm}_seed{a.seed}'
        log=pd.read_csv(directory/'TRAIN_LOG.csv',dtype={'source':str})
        if log.step.tolist()!=list(range(1,spec['updates']+1)) or not set(log.source)<=set(spec['splits']['fit']):raise RuntimeError('Training scope or budget mismatch')
        if not np.isfinite(log.select_dtypes(include='number').to_numpy()).all():raise RuntimeError('Nonfinite training')
        done=json.loads((directory/'TRAIN_COMPLETE.json').read_text());checkpoint=torch_read(directory/'head.pt')
        if arm=='B3_boundary' and 'supervised_transport_implementation_sha256' in spec:
            if done.get('supervised_transport_implementation_sha256')!=spec['supervised_transport_implementation_sha256'] or not {'paired_displacement','generated_displacement'}<=set(log.columns):
                raise RuntimeError('Displacement training provenance missing')
        if sha(directory/'head.pt')!=done['head_sha256'] or checkpoint['protocol_sha256']!=sha(a.trial/'PROTOCOL.json'):raise RuntimeError('Checkpoint provenance mismatch')
        if checkpoint['seed']!=a.seed or checkpoint['arm']!=arm:raise RuntimeError('Checkpoint identity mismatch')
        count=sum(t.numel() for t in checkpoint['delta_state'].values())
        if count!=spec.get('parameter_count',649) or count!=done['head_parameters']:raise RuntimeError('Adapter parameter count mismatch')
        if not done['frozen_base_head_unchanged']:raise RuntimeError('Frozen head changed')
        orders.append(log.source.tolist());training[arm]=done
    if orders[0]!=orders[1]:raise RuntimeError('Different training order')
    if 'generated_implementation_sha256' in spec:
        cache=json.loads((a.trial/'GENERATED_CACHE_COMPLETE.json').read_text())
        if cache['protocol_sha256']!=sha(a.trial/'PROTOCOL.json') or {r['source'] for r in cache['files']}!=set(spec['splits']['fit']):
            raise RuntimeError('Generated cache scope mismatch')
        if cache['n_sources']!=32 or cache['variants_per_source']!=2 or max(cache['q_blockmean_maxabs'],cache['low_preservation_maxabs'])>1e-5:
            raise RuntimeError('Generated training inputs invalid')
        log=pd.read_csv(a.trial/f'B3_boundary_seed{a.seed}/TRAIN_LOG.csv')
        expected=[(s//32)%2 for s in range(spec['updates'])]
        if log.variant.tolist()!=expected:raise RuntimeError('Generated variant schedule changed')
        if training['B3_boundary']['generated_cache_manifest_sha256']!=sha(a.trial/'GENERATED_CACHE_COMPLETE.json'):
            raise RuntimeError('Training cache manifest changed')
        smoke=json.loads((a.trial/'GENERATED_GRADIENT_SMOKE.json').read_text())
        if smoke['protocol_sha256']!=sha(a.trial/'PROTOCOL.json') or smoke['optimizer_updates']!=0 or smoke['fit_sources_checked']!=4:
            raise RuntimeError('Generated gradient check identity mismatch')
        norms=np.array([[r['background_gradient_norm'],r['coarse_structure_gradient_norm']] for r in smoke['metrics']])
        if norms.shape!=(4,2) or not np.isfinite(norms).all() or not (norms>0).all():
            raise RuntimeError('Generated losses did not reach the adapter')
        result['generated_training_contract']={'sources':32,'variants':2,'schedule_verified':True,
            'compute_matched':False,'optimizer_budget_matched':True,
            'generated_gradient_checks_passed':True,'gradient_check_sources':4,
            'input_latent_q_maxabs':cache['q_blockmean_maxabs'],'input_latent_low_maxabs':cache['low_preservation_maxabs']}
    original=gates(pair,gen,'B3_boundary');expanded=expanded_gates(pair,gen)
    result.update(records_verified=True,training=training,original_screen=original,expanded_screen=expanded,
        engineering_screen_pass=original['pass'] and expanded['pass'],latent_invariants=invariants,
        protected_voxels_exact=True,median_editable_volume_fraction=complete['median_editable_volume_fraction'],
        evaluation_files_sha256={f:sha(out/f) for f in ['PAIRED_CASES.csv','GENERATED_CASES.csv','PROTECTION_CASES.csv','COMPLETE.json','LATENT_INVARIANTS.json']})
    dump(a.out,result)
    print(json.dumps({'records_verified':True,'engineering_screen_pass':result['engineering_screen_pass'],
        'failed_checks':[k for k,v in original['checks'].items() if not v]+[k for k,v in expanded['checks'].items() if not v]},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--trial',type=Path,required=True)
    p.add_argument('--split',choices=['tune','audit'],required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',type=Path,required=True);run(p.parse_args())
