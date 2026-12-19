"""One registered common-descent direction from existing fixed gradients.

Uses no image reads, new backpropagation, optimizer updates or step-size search.
"""
import argparse,json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
import torch
from diagnose_outer_diversity_conditioning import normalized_direction
from diagnose_edge_position import summarize
from repair_decoder_trial import private_path,torch_read
from server_diagnosis import dump,sha


def balanced_direction(core, discrepancy, transforms, moments):
    gc=np.concatenate([b.T@g for b,g in zip(transforms,core)])
    gd=np.concatenate([b.T@g for b,g in zip(transforms,discrepancy)])
    nc=float(np.linalg.norm(gc));nd=float(np.linalg.norm(gd))
    if min(nc,nd)<=1e-20 or not np.isfinite([nc,nd]).all():
        raise ValueError('Degenerate component gradient; no two-objective descent claim')
    cosine=float(gc@gd/(nc*nd))
    if cosine<=-1+1e-10:
        raise ValueError('Opposed objectives; no nonzero common direction')
    gradient=core/nc+discrepancy/nd
    direction,rms=normalized_direction(gradient,transforms,moments)
    dc=float(np.sum(direction*core));dd=float(np.sum(direction*discrepancy))
    if max(dc,dd)>=0:raise RuntimeError('Analytic common descent failed')
    return direction,dict(core_coordinate_norm=nc,discrepancy_coordinate_norm=nd,
        component_coordinate_cosine=cosine,equivalent_discrepancy_weight=nc/nd,
        unnormalized_raw_rms=rms,solve_core_derivative=dc,solve_discrepancy_derivative=dd)


def dependencies(a):
    paths={'implementation':Path(__file__),'direction_helper':Path(__file__).with_name('diagnose_outer_diversity_conditioning.py'),
           'independent_audit':a.independent}
    for name in ['PROTOCOL.json','RESULT.json','CASES_PRIVATE.json','DIRECTIONS_PRIVATE.pt']:paths[name]=a.previous/name
    return {k:sha(p) for k,p in paths.items()}


def register(a):
    private_path(a.out)
    result=json.loads((a.previous/'RESULT.json').read_text());audit=json.loads(a.independent.read_text())
    reg=json.loads((a.previous/'PROTOCOL.json').read_text())
    if (audit['status']!='PASS_INDEPENDENT_DIRECTION_AND_SUMMARY_RECOMPUTATION'
            or audit['result_sha256']!=sha(a.previous/'RESULT.json')
            or result['cases_sha256']!=sha(a.previous/'CASES_PRIVATE.json')
            or result['directions_sha256']!=sha(a.previous/'DIRECTIONS_PRIVATE.pt')
            or result['prior_score_reproduction_maxabs']!=0 or not result['fixed_models_exact']):
        raise RuntimeError('Completed two-seed gradient study required')
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json',dict(status='REGISTERED_BEFORE_SINGLE_COMMON_DESCENT_CHECK',hashes=dependencies(a),
        training_seeds=[20260920,20260921],fit_solve=reg['fit_solve'],fit_check=reg['fit_check'],
        optimizer_updates=0,coefficient_fits=0,direction_steps=0,image_reads=0,new_backpropagation=0,
        rule='One direction per seed: negative sum of unit core and unit discrepancy gradients in proposed outer-conditioned coordinates; convert to native direction using B, then normalize to same five-block raw-prediction RMS as prior study. Equivalent objective weight is derived analytically from coordinate gradient norms; no grid, threshold or step-size search.',
        rationale='The fixed unit-weight discrepancy objective still gives positive discrepancy derivatives and negative diversity derivatives for all16first-seed check cases. Test analytic common descent instead of arbitrarily escalating penalty weights.',
        decision='Require observed core/paired/background descent and discrepancy/diversity compatibility on both original16fit-check sets before any zero-start training candidate. Solve common descent alone is not sufficient.',
        limits='Exploratory reuse of stored adaptive fit gradients. No finite step, image quality, null-response, AdamW trajectory, or independent-generalization claim. Original full gates and closed audit unchanged.'))


def run(a):
    reg=json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes']!=dependencies(a) or (a.out/'RESULT.json').exists():raise RuntimeError('Identity changed/result exists')
    payload=torch_read(a.previous/'DIRECTIONS_PRIVATE.pt');cases=json.loads((a.previous/'CASES_PRIVATE.json').read_text())
    if payload['protocol_sha256']!=sha(a.previous/'PROTOCOL.json') or cases['fit_check_sources']!=reg['fit_check']:
        raise RuntimeError('Input scope differs')
    all_rows={};summary={};saved={}
    for seed in reg['training_seeds']:
        label=str(seed);means=payload['seeds'][label]['mean_gradients']
        direction,stats=balanced_direction(means['core_total'],means['difference_discrepancy'],
            payload['proposed_coordinates'],payload['moments'])
        saved[label]=direction;rows=[]
        for case in cases['details'][label]:
            rows.append({k:float(np.sum(direction*np.asarray(g))) for k,g in case['gradients'].items()})
        if len(rows)!=16 or not all(np.isfinite(list(r.values())).all() for r in rows):raise RuntimeError('Invalid check rows')
        all_rows[label]=rows
        summary[label]=dict(solve=stats,check_derivatives=summarize(rows),
            check_mean={k:float(np.mean([r[k] for r in rows])) for k in rows[0]},
            check_negative_count={k:sum(r[k]<0 for r in rows) for k in rows[0]},
            check_positive_count={k:sum(r[k]>0 for r in rows) for k in rows[0]})
    torch.save({'directions':saved,'protocol_sha256':sha(a.out/'PROTOCOL.json')},a.out/'DIRECTIONS_PRIVATE.pt')
    dump(a.out/'CASES_PRIVATE.json',dict(sources=reg['fit_check'],derivatives=all_rows,protocol_sha256=sha(a.out/'PROTOCOL.json')))
    if reg['hashes']!=dependencies(a):raise RuntimeError('Source evidence changed')
    result=dict(status='FIT_ONLY_SINGLE_COMMON_DESCENT_DIRECTION_CHECK',seeds=summary,fit_solve=16,fit_check=16,
        optimizer_updates=0,coefficient_fits=0,direction_steps=0,image_reads=0,new_backpropagation=0,
        protocol_sha256=sha(a.out/'PROTOCOL.json'),cases_sha256=sha(a.out/'CASES_PRIVATE.json'),
        directions_sha256=sha(a.out/'DIRECTIONS_PRIVATE.pt'),limits=reg['limits'])
    dump(a.out/'RESULT.json',result)
    print(json.dumps({'status':result['status'],'result_sha256':sha(a.out/'RESULT.json')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['register','evaluate'])
    for name in ['previous','independent','out']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();(register if a.mode=='register' else run)(a)
