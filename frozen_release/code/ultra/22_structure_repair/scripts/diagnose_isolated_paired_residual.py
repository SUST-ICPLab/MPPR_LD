"""Fixed trial16 residual endpoints and objective directions on original16fit.

No fitting, optimizer steps, scale search, tune/audit images or candidate
promotion. Existing13 calibration coefficients are a diagnostic endpoint only.
"""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
import repair_isolated_intensity_trial as architecture
import repair_conditioned_transport_trial as prior_architecture
import repair_paired_intensity_trial as native_architecture
import repair_generated_trial as generated
import repair_gated_trial as shared
from diagnose_paired_intensity_coupling import checkpoint, measure
from diagnose_paired_inner_calibration import raw_transport_change
from diagnose_linear_capacity import inverse_target
from diagnose_edge_position import summarize
from repair_decoder_trial import protocol, private_path, torch_read, tail_model, full_loss, roi_mean
from independent_boundary_metrics import otsu_contour
from server_diagnosis import dump, sha

ARMS = ['B0', 'control07', 'trial13', 'trial16', 'residual_zero16', 'calibration_on13', 'calibration_on16']


def endpoint_states(state13, state16, coefficients):
    beta = torch.as_tensor(coefficients).to(state16['paired_intensity.weight'])
    if beta.shape != (676,) or not torch.isfinite(beta).all(): raise ValueError('Expected finite676 coefficients')
    clone = lambda state: {k:v.clone() for k,v in state.items()}
    mapped = native_architecture.map_previous_state(state13)
    result = {'trial13':mapped, 'trial16':clone(state16), 'residual_zero16':clone(state16),
              'calibration_on13':clone(mapped), 'calibration_on16':clone(state16)}
    for key in ['paired_intensity.weight', 'paired_intensity.bias']:
        result['residual_zero16'][key].zero_()
    for name in ['calibration_on13','calibration_on16']:
        result[name]['paired_intensity.weight'] = beta[:-1].reshape(1,25,3,3,3).clone()
        result[name]['paired_intensity.bias'] = beta[-1:].clone()
    return result


def dependencies(a):
    paths = {'implementation':Path(__file__), 'architecture':Path(architecture.__file__),
             'native_architecture':Path(native_architecture.__file__),
             'calibration_protocol':a.calibration/'PROTOCOL.json', 'calibration_result':a.calibration/'RESULT.json',
             'calibration_weights':a.calibration/'CALIBRATION_WEIGHTS_PRIVATE.pt',
             'calibration_cases':a.calibration/'CASES_PRIVATE.json'}
    for name in ['diagnose_paired_intensity_coupling.py','diagnose_paired_inner_calibration.py',
                 'diagnose_linear_capacity.py','repair_decoder_trial.py','independent_boundary_metrics.py','diagnose_edge_position.py']:
        paths[name] = Path(__file__).with_name(name)
    for label,trial in [('current',a.trial),('previous',a.previous)]:
        for name in ['PROTOCOL.json','SELECTION.json','VERIFICATION.json','SUPPLEMENTAL_SAFETY.json',
                     'B3_boundary_seed20260920/head.pt','B1_original_seed20260920/head.pt']:
            paths[label+'_'+name] = trial/name
    paths['matched_comparison'] = a.trial/'TRIAL13_COMPARISON.json'
    return {k:sha(v) for k,v in paths.items()}


def register(a):
    private_path(a.out); architecture.install(a.trial); prior_architecture.install(a.previous)
    spec = protocol(a.trial); prior = protocol(a.previous)
    selection = json.loads((a.trial/'SELECTION.json').read_text())
    verification = json.loads((a.trial/'VERIFICATION.json').read_text())
    safety = json.loads((a.trial/'SUPPLEMENTAL_SAFETY.json').read_text())
    calibration = json.loads((a.calibration/'PROTOCOL.json').read_text())
    calibrated = json.loads((a.calibration/'RESULT.json').read_text())
    comparison = json.loads((a.trial/'TRIAL13_COMPARISON.json').read_text())
    if (spec['splits'] != prior['splits'] or selection['selected'] is not None
            or [k for k,v in selection['results']['B3_boundary']['checks'].items() if not v] != ['beats_equal_budget_control']
            or not selection['expanded_checks']['pass'] or not verification['records_verified']
            or not verification['own_core_gradient_exclusion_exact_192steps']
            or not all(safety['checks'].values()) or any(comparison['unchanged_metric_reproduction'].values())):
        raise RuntimeError('Completed isolated16 failure required')
    if (calibration['hashes']['trial'] != sha(a.previous/'PROTOCOL.json')
            or calibration['hashes']['candidate'] != sha(a.previous/'B3_boundary_seed20260920/head.pt')
            or calibration['fit_check'] != spec['splits']['fit'][1::2]
            or calibration['fit_solve'] != spec['splits']['fit'][::2]
            or calibrated['protocol_sha256'] != sha(a.calibration/'PROTOCOL.json')
            or calibrated['n_fit_check'] != 16 or calibrated['n_fit_solve'] != 16
            or calibrated['status'] != 'FIT_ONLY_PAIRED_INNER_INTENSITY_CAPACITY'):
        raise RuntimeError('Original13 fixed calibration identity required')
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json', {'status':'REGISTERED_BEFORE_FIXED_ISOLATED16_RESIDUAL_DIAGNOSIS',
        'hashes':dependencies(a), 'sources':spec['splits']['fit'][1::2], 'arms':ARMS,
        'optimizer_updates':0, 'new_fits':0, 'generated_variants':[0,1],
        'endpoints':'Native13/native16, zero16 residual, fixed original13 calibration residual on13 and16. No coefficient scaling or optimization.',
        'directions':'At actual16 paired output, derivatives of original full AE loss and boundary L1 toward zero residual and fixed13 calibration. Gradients only for dedicated residual; report both components and their sum.',
        'checks':'Exact13/control mapping; all residual-only endpoints leave generated and gate<=0 output exact; original protection/single cumulative cap; replay old13 calibration metrics within2e-7; source records unchanged.',
        'decision':'Separate learned paired residual contribution from small core drift, and test whether fixed feasible residual direction decreases the actual objective. Does not alone establish moving-target or conditioning causality.',
        'limits':'Original16fit-check sources, already seen by core training. Existing calibration fit only on original16fit-solve. No new fitting/updates, tune/audit access, full null screen or accepted candidate. Automatic contours are not expert anatomy.'})


def run(a):
    shared.setup(); architecture.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes'] != dependencies(a) or (a.out/'RESULT.json').exists(): raise RuntimeError('Registration changed/result exists')
    if reg['sources'] != spec['splits']['fit'][1::2] or reg['arms'] != ARMS: raise RuntimeError('Scope changed')
    payload = torch_read(a.calibration/'CALIBRATION_WEIGHTS_PRIVATE.pt')
    if payload['protocol_sha256'] != sha(a.calibration/'PROTOCOL.json'): raise RuntimeError('Calibration weight provenance changed')
    old_cases = json.loads((a.calibration/'CASES_PRIVATE.json').read_text())
    if old_cases['sources'] != reg['sources']: raise RuntimeError('Calibration source order changed')
    ae = shared.base_model(a); head = tail_model(ae); del ae
    old_state = checkpoint(a.previous,'B3_boundary'); state = checkpoint(a.trial,'B3_boundary')
    states = endpoint_states(old_state,state,payload['coefficients']); states['control07'] = checkpoint(a.trial,'B1_original')
    models = {}
    for name,weights in states.items():
        models[name] = architecture.PairedIntensityAdapter(head).eval(); models[name].delta.load_state_dict(weights)
    previous = architecture.branch.BranchTransportAdapter(head).eval(); previous.delta.load_state_dict(old_state)
    previous_control = architecture.branch.BranchTransportAdapter(head).eval()
    previous_control.delta.load_state_dict(checkpoint(a.previous,'B1_original')); del head
    records = generated.cache_records(a); rows = {arm:[] for arm in ARMS}; directions=[]; fits=[]; replay_max=0.
    for n,source in enumerate(reg['sources'],1):
        item = shared.cache_item(spec,source,'fit'); gate = architecture.transport.transport_gate(item)
        f = item['features'][None].cuda(); target = item['target'][0].numpy(); gn = gate[0,0].cpu().numpy()
        boundary = item['boundary'][0].numpy().astype(bool); outer = item['outer_band'].numpy().astype(bool)
        reference,_ = otsu_contour(target)
        batch = {k:item[k][None].cuda().float() for k in ['target','lesion','boundary','far','interior']}
        with torch.no_grad():
            outputs = {'B0':torch.tanh(models['trial16'].base(f))}
            outputs.update({name:model(f,gate,purpose='paired') for name,model in models.items()})
            if not torch.equal(outputs['trial13'],previous(f,gate,purpose='paired')) or not torch.equal(outputs['control07'],previous_control(f,gate,purpose='paired')):
                raise RuntimeError('Native13/control mapping differs')
            values = {}
            for name,output in outputs.items():
                if not torch.isfinite(output).all() or not torch.equal(output[gate==0],outputs['B0'][gate==0]) or float((abs(output-outputs['B0'])-.15*abs(gate)).max())>1e-6:
                    raise RuntimeError('Protection/cap failed')
                value = measure(output[0,0].cpu().numpy(),target,boundary,outer,gn,reference)
                loss,_ = full_loss(output,batch,'B1_original')
                value.update(paired_original_objective=float(loss),paired_photometric_objective=float(loss+roi_mean(abs(output-batch['target']),batch['boundary'])))
                values[name] = value
            for name,old_name in [('B0','B0'),('control07','control07'),('trial13','trial13'),('calibration_on13','paired_inner_calibration')]:
                for key,value in old_cases['metrics'][old_name][n-1].items():
                    if key in values[name]: replay_max=max(replay_max,abs(values[name][key]-value))
            if replay_max>2e-7: raise RuntimeError('Old calibration endpoints do not reproduce')
            for name,anchor in [('residual_zero16','trial16'),('calibration_on16','trial16'),('calibration_on13','trial13')]:
                if not torch.equal(outputs[name][gate<=0],outputs[anchor][gate<=0]): raise RuntimeError('Outer/protected drift')
            gen = generated.generated_item(a,spec,source,records)
            for variant in [0,1]:
                gf = gen['features'][variant:variant+1].cuda()
                generated_output = {name:models[name](gf,gate,purpose='generated') for name in ['trial13','trial16','residual_zero16','calibration_on13','calibration_on16']}
                for name,anchor in [('residual_zero16','trial16'),('calibration_on16','trial16'),('calibration_on13','trial13')]:
                    if not torch.equal(generated_output[name],generated_output[anchor]): raise RuntimeError('Residual entered generated output')
            model=models['trial16'];x=torch.cat([f,gate],1);base=outputs['B0']
            raw=model.delta.intensity(x);intensity=torch.where(gate>0,raw[:,:1],raw[:,1:2])
            field=model.delta.displacement(x,gate,purpose='paired')
            warp=raw_transport_change(base,field,architecture.transport.TransportAdapter.normal(gate))
            label=inverse_target(target,base[0,0].cpu().numpy(),gn)-intensity[0,0].cpu().numpy()-warp[0,0].cpu().numpy()
            mask=gn>0;weight=gn[mask]**2;denom=max(float(weight.sum()),1e-12)
            fit={}
            for name in ['trial16','residual_zero16','calibration_on16']:
                pred=models[name].delta.paired_intensity(x)[0,0].cpu().numpy()
                fit[name+'_raw_weighted_mse']=float((weight*(pred[mask]-label[mask])**2).sum()/denom)
                fit[name+'_raw_absmean']=float(abs(pred[mask]).mean())
            fits.append(fit)
        output=models['trial16'].paired_training_prediction(f,gate)
        original,_=full_loss(output,batch,'B1_original');boundary_loss=roi_mean(abs(output-batch['target']),batch['boundary'])
        parameters=tuple(models['trial16'].delta.paired_intensity.parameters())
        gs=[torch.autograd.grad(loss,parameters,retain_graph=i==0) for i,loss in enumerate([original,boundary_loss])]
        direction={}
        for name in ['residual_zero16','calibration_on16']:
            delta=[q.detach()-p.detach() for q,p in zip(models[name].delta.paired_intensity.parameters(),parameters)]
            for label,gradient in zip(['original','boundary'],gs):
                direction[name+'_'+label+'_derivative']=float(sum((g*d).sum() for g,d in zip(gradient,delta)))
            direction[name+'_total_derivative']=direction[name+'_original_derivative']+direction[name+'_boundary_derivative']
        directions.append(direction)
        for name,value in values.items():
            row=dict(value)
            for anchor in ['B0','control07','trial13','trial16']:
                row.update({k+'_ratio_vs_'+anchor:v/max(values[anchor][k],1e-8) for k,v in value.items()})
            rows[name].append(row)
        dump(a.out/'CASES_PRIVATE.json',{'sources':reg['sources'][:n],'metrics':rows,'directions':directions,'residual_fits':fits})
        print(f'ISOLATED RESIDUAL DIAGNOSIS {n}/16',flush=True)
    if reg['hashes'] != dependencies(a): raise RuntimeError('Source records changed')
    comparisons={name:{k:{'better':sum(x[k]<y[k]-1e-8 for x,y in zip(row,rows['trial16'])),
        'worse':sum(x[k]>y[k]+1e-8 for x,y in zip(row,rows['trial16']))} for k in ['boundary_l1','global_l1','paired_photometric_objective','asd']}
        for name,row in rows.items()}
    dump(a.out/'RESULT.json',{'status':'FIT_ONLY_FIXED_ISOLATED16_RESIDUAL_DIAGNOSIS','n_fit_sources':16,
        'optimizer_updates':0,'new_fits':0,'original13_control_mapping_exact':True,'calibration_metric_replay_maxabs':replay_max,
        'generated_and_outer_exclusion_exact':True,'protection_and_cap':'PASS','source_records_unchanged':True,
        'metrics':{k:summarize(v) for k,v in rows.items()},'directions':summarize(directions),'residual_fits':summarize(fits),
        'descent_source_counts':{k:sum(row[k]<0 for row in directions) for k in directions[0]},
        'comparison_counts_vs16':comparisons,'protocol_sha256':sha(a.out/'PROTOCOL.json'),'limits':reg['limits']})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['register','evaluate'])
    for name in ['asset-root','trial','previous','calibration','out']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();(register if a.mode=='register' else run)(a)
