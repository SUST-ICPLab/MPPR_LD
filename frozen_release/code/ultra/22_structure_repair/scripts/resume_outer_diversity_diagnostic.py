"""Resume fixed-model gradient study with exact original NumPy score replay.

Preserve original failed job/code, matrices, solve gradients and three check
rows. GPU differentiable reductions remain unchanged; their rounding difference
is descriptive. Quality/safety thresholds are not altered.
"""
import argparse
import copy
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
import diagnose_outer_diversity_conditioning as original
from server_diagnosis import dump, sha


def dependencies(a):
    paths = {'resume_implementation': Path(__file__), 'original_protocol': a.original/'PROTOCOL.json',
        'original_cases': a.original/'CASES_PRIVATE.json', 'original_directions': a.original/'DIRECTIONS_PRIVATE.pt',
        'original_exit': a.exit_record, 'reduction_probe': a.probe}
    return dict(original.dependencies(a), **{k:sha(p) for k,p in paths.items()})


def register(a):
    original.private_path(a.out); original.architecture.install(a.trial)
    reg = json.loads((a.original/'PROTOCOL.json').read_text()); probe = json.loads(a.probe.read_text())
    cases = json.loads((a.original/'CASES_PRIVATE.json').read_text())
    if (reg['hashes'] != original.dependencies(a) or json.loads(a.exit_record.read_text())['exit_code'] != 1
            or probe['protocol_sha256'] != sha(a.original/'PROTOCOL.json')
            or probe['completed_before_failure'] != 3 or any(probe['same_numpy_minus_original'].values())
            or set(cases['derivatives']) != {'20260920'} or len(cases['derivatives']['20260920']) != 3):
        raise RuntimeError('Verified reduction-only interruption required')
    a.out.mkdir(exist_ok=False)
    reg = copy.deepcopy(reg); reg.update(status='REGISTERED_FIXED_GRADIENT_RESUME_ORIGINAL_NUMPY_REPLAY',
        hashes=dependencies(a), original_protocol_sha256=sha(a.original/'PROTOCOL.json'),
        reproduction='Use original NumPy boundary/global/diversity arithmetic and require exact score replay for all32seed/source checks. Preserve unmodified differentiable GPU reductions and report their difference descriptively. No quality/safety threshold changed.',
        resumed_work='Reuse all input matrices and first-seed16solve mean gradients, retain3completed check rows. Add exact NumPy replay to all check cases. Recompute the interrupted fourth case because its gradients were not saved; continue remaining cases and second seed. Zero optimizer steps.')
    dump(a.out/'PROTOCOL.json', reg)


def reference_values(model, item, gate, gen):
    with torch.no_grad():
        output = model(item['features'][None].cuda(), gate, purpose='paired')[0,0].cpu().numpy()
        target = item['target'][0].numpy(); boundary = item['boundary'][0].numpy().astype(bool)
        values = {'actual_paired_boundary':float(abs(output-target)[boundary].mean()),
                  'actual_paired_global':float(abs(output-target).mean())}
        outputs=[];baselines=[]
        for v in [0,1]:
            f=gen['features'][v:v+1].cuda()
            outputs.append(model(f,gate,purpose='generated')[0,0].cpu().numpy())
            baselines.append(torch.tanh(model.base(f))[0,0].cpu().numpy())
        values['whole_diversity_ratio']=float(abs(outputs[0]-outputs[1]).mean()/max(abs(baselines[0]-baselines[1]).mean(),1e-8))
    return values


def run(a):
    original.shared.setup();original.architecture.install(a.trial);spec=original.protocol(a.trial)
    reg=json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes']!=dependencies(a) or (a.out/'RESULT.json').exists():raise RuntimeError('Changed identity/result')
    old_cases=json.loads((a.original/'CASES_PRIVATE.json').read_text())
    old_directions=original.torch_read(a.original/'DIRECTIONS_PRIVATE.pt')
    if old_cases['protocol_sha256']!=sha(a.original/'PROTOCOL.json') or old_directions['protocol_sha256']!=sha(a.original/'PROTOCOL.json'):
        raise RuntimeError('Original stored data identity mismatch')
    prior=json.loads((a.diagnostic/'CASES_PRIVATE.json').read_text())
    if prior['sources']!=reg['fit_check']:raise RuntimeError('Source scope changed')
    moments=old_directions['moments'];old=old_directions['current_coordinates'];new=old_directions['proposed_coordinates']
    if set(old_directions['seeds'])!={'20260920'}:raise RuntimeError('Unexpected completed seed scope')
    cache=original.generated.cache_records(a);ae=original.shared.base_model(a);head=original.tail_model(ae);del ae
    rows=copy.deepcopy(old_cases['derivatives']);details=copy.deepcopy(old_cases['details'])
    direction_payload=copy.deepcopy(old_directions['seeds']);summary={};gpu_difference=0.;replay=0.
    for seed in reg['training_seeds']:
        label=str(seed);model=original.load_model(a,head,seed)
        snap={k:v.detach().clone() for k,v in model.state_dict().items()}
        if seed==20260920:
            gradients=direction_payload[label]['mean_gradients']
        else:
            gradients={key:np.zeros((5,676)) for key in ['core_total','difference_discrepancy']}
            rows[label]=[];details[label]=[]
            for n,source in enumerate(reg['fit_solve'],1):
                item=original.shared.cache_item(spec,source,'fit');gate=original.architecture.transport.transport_gate(item)
                gen=original.generated.generated_item(a,spec,source,cache)
                vectors,values=original.source_gradients(model,item,gate,gen)
                for key in gradients:gradients[key]+=vectors[key]/16
                print(f'OUTER DIVERSITY RESUME {seed} fit_solve {n}/16',flush=True)
        directions={};stats={}
        for name,coords,gradient in [(original.DIRECTIONS[0],old,gradients['core_total']),
                (original.DIRECTIONS[1],new,gradients['core_total']),
                (original.DIRECTIONS[2],new,gradients['core_total']+gradients['difference_discrepancy'])]:
            directions[name],rms=original.normalized_direction(gradient,coords,moments)
            if seed==20260920 and not np.array_equal(directions[name],direction_payload[label]['directions'][name]):
                raise RuntimeError('Reused direction changed')
            stats[name]=dict(unnormalized_raw_rms=rms,
                normalized_raw_rms=float(np.sqrt(sum(v@m@v for v,m in zip(directions[name],moments))/5)),
                solve_core_derivative=float(np.sum(directions[name]*gradients['core_total'])),
                solve_discrepancy_derivative=float(np.sum(directions[name]*gradients['difference_discrepancy'])))
        direction_payload[label]={'directions':directions,'mean_gradients':gradients}
        torch.save({'moments':moments,'current_coordinates':old,'proposed_coordinates':new,'seeds':direction_payload,
            'protocol_sha256':sha(a.out/'PROTOCOL.json')},a.out/'DIRECTIONS_PRIVATE.pt')
        reused=len(rows[label])
        for n,source in enumerate(reg['fit_check'],1):
            item=original.shared.cache_item(spec,source,'fit');gate=original.architecture.transport.transport_gate(item)
            gen=original.generated.generated_item(a,spec,source,cache)
            if n<=reused:
                values=details[label][n-1]['values']
            else:
                vectors,values=original.source_gradients(model,item,gate,gen)
                row={name+'__'+metric:float(np.sum(direction*gradient)) for name,direction in directions.items() for metric,gradient in vectors.items()}
                if not all(np.isfinite(v) for v in row.values()):raise RuntimeError('Nonfinite derivatives')
                rows[label].append(row);details[label].append({'values':values,'gradients':{k:v.tolist() for k,v in vectors.items()}})
            refs=reference_values(model,item,gate,gen);details[label][n-1]['reference_numpy_values']=refs
            for metric,purpose,key in [('actual_paired_boundary','paired','boundary_l1'),('actual_paired_global','paired','global_l1'),
                    ('whole_diversity_ratio','generated','whole_diversity_ratio')]:
                replay=max(replay,abs(refs[metric]-prior['metrics'][purpose]['seed'+label[-2:]][n-1][key]))
                gpu_difference=max(gpu_difference,abs(values[metric]-refs[metric]))
            if replay!=0:raise RuntimeError('Exact original NumPy replay failed')
            dump(a.out/'CASES_PRIVATE.json',{'fit_check_sources':reg['fit_check'],'derivatives':rows,'details':details,'protocol_sha256':sha(a.out/'PROTOCOL.json')})
            print(f'OUTER DIVERSITY RESUME {seed} fit_check {n}/16',flush=True)
        if any(not torch.equal(v,snap[k]) for k,v in model.state_dict().items()):raise RuntimeError('Model changed')
        rr=rows[label];summary[label]=dict(solve_directions=stats,check_derivatives=original.summarize(rr),
            check_mean={k:float(np.mean([r[k] for r in rr])) for k in rr[0]},
            check_negative_count={k:sum(r[k]<0 for r in rr) for k in rr[0]},
            check_positive_count={k:sum(r[k]>0 for r in rr) for k in rr[0]})
        del model,snap
    if reg['hashes']!=dependencies(a):raise RuntimeError('Source dependencies changed')
    dump(a.out/'RESULT.json',dict(status='FIT_ONLY_TWO_SEED_OUTER_DIVERSITY_GRADIENT_STUDY',
        fit_solve_sources=16,fit_check_sources=16,seeds=summary,
        input_matrices_reused_exact=True,first_seed_solve_reused_exact=True,completed_check_rows_reused=3,
        optimizer_updates=0,coefficient_fits=0,direction_steps=0,fixed_models_exact=True,protection_and_cap='PASS',
        prior_score_reproduction_maxabs=replay,gpu_numpy_reduction_maxabs=gpu_difference,
        protocol_sha256=sha(a.out/'PROTOCOL.json'),original_protocol_sha256=sha(a.original/'PROTOCOL.json'),
        cases_sha256=sha(a.out/'CASES_PRIVATE.json'),directions_sha256=sha(a.out/'DIRECTIONS_PRIVATE.pt'),limits=reg['limits']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['register','resume'])
    for name in ['asset-root','trial','diagnostic','independent','out','original','exit-record','probe']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();(register if a.mode=='register' else run)(a)
