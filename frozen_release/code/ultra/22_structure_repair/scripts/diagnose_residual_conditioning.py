"""Input-only paired residual coordinates and held-out-fit gradient directions.

Fixed16 model; no parameter updates, fitted targets, step-size search or tune.
"""
import argparse,json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
import torch
import repair_isolated_intensity_trial as architecture
import repair_gated_trial as shared
from diagnose_branch_conditioning import feature_transform,unit_functional_direction,alignment
from diagnose_linear_capacity import design_rows,SAMPLE_PER_SIDE,RIDGE
from diagnose_edge_position import summarize
from diagnose_paired_intensity_coupling import checkpoint
from repair_decoder_trial import protocol,private_path,tail_model,full_loss,roi_mean,torch_read
from server_diagnosis import dump,sha


def dependencies(a):
    paths={'implementation':Path(__file__),'trial_protocol':a.trial/'PROTOCOL.json',
           'checkpoint':a.trial/'B3_boundary_seed20260920/head.pt',
           'diagnostic_protocol':a.diagnostic/'PROTOCOL.json','diagnostic_result':a.diagnostic/'RESULT.json',
           'diagnostic_cases':a.diagnostic/'CASES_PRIVATE.json',
           'calibration_protocol':a.calibration/'PROTOCOL.json','calibration_weights':a.calibration/'CALIBRATION_WEIGHTS_PRIVATE.pt'}
    for name in ['repair_isolated_intensity_trial.py','paired_intensity_isolation.py','repair_paired_intensity_trial.py',
                 'diagnose_branch_conditioning.py','diagnose_linear_capacity.py','repair_decoder_trial.py']:
        paths[name]=Path(__file__).with_name(name)
    return {k:sha(v) for k,v in paths.items()}


def register(a):
    private_path(a.out);architecture.install(a.trial);spec=protocol(a.trial)
    result=json.loads((a.diagnostic/'RESULT.json').read_text());prior=json.loads((a.diagnostic/'PROTOCOL.json').read_text())
    if (result['status']!='FIT_ONLY_FIXED_ISOLATED16_RESIDUAL_DIAGNOSIS' or result['n_fit_sources']!=16
        or result['protocol_sha256']!=sha(a.diagnostic/'PROTOCOL.json')
        or prior['hashes']['current_PROTOCOL.json']!=sha(a.trial/'PROTOCOL.json')
        or prior['hashes']['current_B3_boundary_seed20260920/head.pt']!=sha(a.trial/'B3_boundary_seed20260920/head.pt')
        or prior['hashes']['calibration_weights']!=sha(a.calibration/'CALIBRATION_WEIGHTS_PRIVATE.pt')
        or prior['sources']!=spec['splits']['fit'][1::2]
        or result['optimizer_updates']!=0 or result['new_fits']!=0
        or not result['generated_and_outer_exclusion_exact'] or result['protection_and_cap']!='PASS'):
        raise RuntimeError('Completed fixed16 residual diagnosis required')
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json',{'status':'REGISTERED_BEFORE_PAIRED_RESIDUAL_CONDITIONING_DIAGNOSIS',
        'hashes':dependencies(a),'fit_solve':spec['splits']['fit'][::2],'fit_check':spec['splits']['fit'][1::2],
        'seed':20260922,'sample_per_source':SAMPLE_PER_SIDE,'ridge':RIDGE,
        'optimizer_updates':0,'coefficient_fits':0,'direction_steps':0,
        'moments':'Existing25channel3cubed+intercept,2048 inner gate>0 samples/source without replacement, gate squared weights. Feature RMS scaling and symmetric inverse square root with fixed ridge0.001, intercept unpenalized. No MRI target or evaluation contour in input moments.',
        'objective':'Actual16 summed paired output; original full_loss(B1_original)+boundary L1. All core parameters detached. Average dedicated residual gradient over16fit-solve.',
        'directions':'Negative raw mean gradient versus B B^T preconditioned negative mean gradient. Both normalized to unit predicted raw-residual RMS on same solve moments. Check original/boundary/total derivatives on16fit-check; no line search or weight update.',
        'reference':'Alignment to prior calibration-minus16 residual is descriptive only; never a gradient target or matrix input.',
        'decision':'Require held-out-fit descent improvement beyond covariance diagnostics before considering parameterization change. This does not prove moving-target causality or quality gains.',
        'limits':'Adaptive original16/16fit;16 core sawall32. No optimizer steps, new coefficient fit, tune/audit images, generated quality test or promotion. Fixed matrices and gradients private.'})


def run(a):
    shared.setup();architecture.install(a.trial);spec=protocol(a.trial);reg=json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes']!=dependencies(a) or (a.out/'RESULT.json').exists():raise RuntimeError('Registration changed/result exists')
    old=json.loads((a.diagnostic/'CASES_PRIVATE.json').read_text())
    if old['sources']!=reg['fit_check']:raise RuntimeError('Source order differs')
    ae=shared.base_model(a);model=architecture.PairedIntensityAdapter(tail_model(ae));del ae
    model.delta.load_state_dict(checkpoint(a.trial,'B3_boundary'));model.eval()
    snapshot={k:v.detach().clone() for k,v in model.state_dict().items()}
    parameters=tuple(model.delta.paired_intensity.parameters())
    vector=lambda tensors:np.concatenate([p.detach().cpu().double().numpy().ravel() for p in tensors])
    theta=vector(parameters);payload=torch_read(a.calibration/'CALIBRATION_WEIGHTS_PRIVATE.pt')
    if payload['protocol_sha256']!=sha(a.calibration/'PROTOCOL.json'):raise RuntimeError('Calibration provenance changed')
    reference=np.asarray(payload['coefficients'],np.float64)-theta
    gram=np.zeros((676,676),np.float64);mass=0.;count=0;mean_gradient=np.zeros(676,np.float64)
    rng=np.random.default_rng(reg['seed']);rows=[];directions={};replay=0.
    for split in ['fit_solve','fit_check']:
        for n,source in enumerate(reg[split],1):
            item=shared.cache_item(spec,source,'fit');gate=architecture.transport.transport_gate(item)
            f=item['features'][None].cuda();gn=gate[0,0].cpu().numpy()
            if split=='fit_solve':
                coords=np.argwhere(gn>0);chosen=coords[rng.choice(len(coords),min(len(coords),reg['sample_per_source']),replace=False)]
                design=design_rows(item['features'].numpy(),gn,chosen);strength=abs(gn[tuple(chosen.T)]).astype(np.float64)
                weighted=design*strength[:,None];gram+=weighted.T@weighted;mass+=float(strength@strength);count+=len(chosen)
            batch={k:item[k][None].cuda().float() for k in ['target','lesion','boundary','far','interior']}
            output=model.paired_training_prediction(f,gate)
            with torch.no_grad():
                base=torch.tanh(model.base(f))
                if not torch.equal(output,model(f,gate,purpose='paired')) or not torch.equal(output[gate==0],base[gate==0]) or float((abs(output-base)-.15*abs(gate)).max())>1e-6:
                    raise RuntimeError('Actual output/protection/cap mismatch')
            original,_=full_loss(output,batch,'B1_original');boundary=roi_mean(abs(output-batch['target']),batch['boundary'])
            parts={'original':original,'boundary':boundary,'total':original+boundary}
            if split=='fit_solve':mean_gradient+=vector(torch.autograd.grad(parts['total'],parameters))
            else:
                prior=old['metrics']['trial16'][n-1]
                replay=max(replay,abs(float(original.detach())-prior['paired_original_objective']),abs(float(parts['total'].detach())-prior['paired_photometric_objective']))
                if replay>2e-7:raise RuntimeError('Original16 objective failed to reproduce')
                row={}
                for name,value in parts.items():
                    g=vector(torch.autograd.grad(value,parameters,retain_graph=name!='total'))
                    for label,direction in directions.items():row[label+'_'+name+'_derivative']=float(g@direction)
                rows.append(row);dump(a.out/'CASES_PRIVATE.json',{'sources':reg[split][:n],'metrics':rows})
            dump(a.out/'PROGRESS_PRIVATE.json',{'stage':split,'completed':n,'total':16})
            print(f'PAIRED RESIDUAL CONDITIONING {split} {n}/16',flush=True)
        if split=='fit_solve':
            transform,moment,stats=feature_transform(gram,mass,reg['ridge']);mean_gradient/=len(reg[split])
            for name,direction in [('raw',-mean_gradient),('conditioned',-(transform@(transform.T@mean_gradient)))]:
                direction,rms=unit_functional_direction(direction,moment);directions[name]=direction
                stats[name+'_unnormalized_rms']=rms;stats[name+'_solve_derivative']=float(mean_gradient@direction)
                stats.update({name+'_toward_calibration_'+k:v for k,v in alignment(direction,reference,moment).items()})
            torch.save({'status':'INPUT_COORDINATE_DIAGNOSTIC_NOT_CANDIDATE','transform':transform,'moment':moment,
                        'mean_gradient':mean_gradient,'directions':directions,'protocol_sha256':sha(a.out/'PROTOCOL.json')},a.out/'PRECONDITIONER_PRIVATE.pt')
    if any(not torch.equal(v,snapshot[k]) for k,v in model.state_dict().items()) or reg['hashes']!=dependencies(a):raise RuntimeError('Source model/records changed')
    dump(a.out/'RESULT.json',{'status':'FIT_ONLY_PAIRED_RESIDUAL_CONDITIONING_DIAGNOSIS','n_fit_solve':16,'n_fit_check':16,
        'optimizer_updates':0,'coefficient_fits':0,'direction_steps':0,'samples':count,'input_moments':stats,
        'directional_derivatives':summarize(rows),'mean_derivatives':{k:float(np.mean([r[k] for r in rows])) for k in rows[0]},
        'negative_counts':{k:sum(r[k]<0 for r in rows) for k in rows[0]},
        'conditioned_more_negative_counts':{k:sum(r['conditioned_'+k+'_derivative']<r['raw_'+k+'_derivative'] for r in rows) for k in parts},
        'objective_reproduction_maxabs':replay,'fixed_model_exact':True,'protection_and_cap':'PASS',
        'protocol_sha256':sha(a.out/'PROTOCOL.json'),'limits':reg['limits']})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['register','evaluate'])
    for name in ['asset-root','trial','diagnostic','calibration','out']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();(register if a.mode=='register' else run)(a)
