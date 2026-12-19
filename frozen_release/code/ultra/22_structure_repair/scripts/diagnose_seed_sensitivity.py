"""Fixed fit-only branch probes after repair17 fails its second seed.

No new coefficient fit, optimizer update, scale search, audit/tune image access
or candidate promotion. Cross-seed tensors are diagnostic counterfactuals only.
"""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
import torch
import repair_conditioned_residual_trial as architecture
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_decoder_trial import protocol,private_path,torch_read,tail_model,full_loss,roi_mean
from diagnose_paired_intensity_coupling import measure
from diagnose_edge_position import summarize
from independent_boundary_metrics import otsu_contour
from server_diagnosis import dump,sha

PAIRED_ARMS=['B0','control20','control21','seed20','seed21','seed21_residual20','seed20_residual21',
             'seed21_zero_residual','seed20_zero_residual','seed21_inner_core20','seed21_outer20','seed21_control_intensity21']
GENERATED_ARMS=['B0','control20','control21','seed20','seed21','seed21_inner_core20','seed21_outer20','seed21_control_intensity21']


def recombine(state20,state21,control21):
    if set(state20)!=set(state21) or set(state20)!=set(control21):raise ValueError('Native schemas differ')
    clone=lambda s:{k:v.clone() for k,v in s.items()}
    states={'seed20':clone(state20),'seed21':clone(state21)}
    for name,base,other in [('seed21_residual20',state21,state20),('seed20_residual21',state20,state21)]:
        states[name]=clone(base)
        for key in ['paired_intensity.weight','paired_intensity.bias']:states[name][key]=other[key].clone()
    for name,base in [('seed21_zero_residual',state21),('seed20_zero_residual',state20)]:
        states[name]=clone(base)
        for key in ['paired_intensity.weight','paired_intensity.bias']:states[name][key].zero_()
    states['seed21_inner_core20']=clone(state21);states['seed21_outer20']=clone(state21)
    states['seed21_control_intensity21']=clone(state21)
    for key in ['weight','bias']:
        states['seed21_inner_core20']['intensity.'+key][:1]=state20['intensity.'+key][:1].clone()
        for purpose in ['paired','generated']:
            states['seed21_inner_core20']['inner_transport.'+purpose+'.'+key]=state20['inner_transport.'+purpose+'.'+key].clone()
        states['seed21_outer20']['intensity.'+key][1:]=state20['intensity.'+key][1:].clone()
        states['seed21_outer20']['outer_transport.'+key]=state20['outer_transport.'+key].clone()
        states['seed21_control_intensity21']['intensity.'+key]=control21['intensity.'+key].clone()
    return states


def checkpoint(a,arm,seed):
    path=a.trial/f'{arm}_seed{seed}/head.pt';ck=torch_read(path)
    if (ck['protocol_sha256']!=sha(a.trial/'PROTOCOL.json') or ck['seed']!=seed or ck['arm']!=arm
            or sha(path)!=json.loads((path.parent/'TRAIN_COMPLETE.json').read_text())['head_sha256']):
        raise RuntimeError('Checkpoint identity mismatch')
    return ck['delta_state']


def dependencies(a):
    paths={'implementation':Path(__file__),'architecture':Path(architecture.__file__),
           'measurement':Path(__file__).with_name('diagnose_paired_intensity_coupling.py'),
           'summary':Path(__file__).with_name('diagnose_edge_position.py'),
           'contour':Path(__file__).with_name('independent_boundary_metrics.py'),
           'first_independent':a.first_independent,'second_independent':a.second_independent}
    for name in ['PROTOCOL.json','SECOND_SEED_COMPLETE.json','VERIFICATION.json','VERIFICATION_SEED20260921.json',
                 'SUPPLEMENTAL_SAFETY.json','SUPPLEMENTAL_SAFETY_SEED20260921.json',
                 'B3_boundary_seed20260920/head.pt','B3_boundary_seed20260921/head.pt',
                 'B1_original_seed20260920/head.pt','B1_original_seed20260921/head.pt']:
        paths[name]=a.trial/name
    return {k:sha(p) for k,p in paths.items()}


def register(a):
    private_path(a.out);architecture.install(a.trial);spec=protocol(a.trial)
    first=json.loads(a.first_independent.read_text());second=json.loads(a.second_independent.read_text())
    if (not first['first_seed_all_gates_pass'] or second['second_seed_all_gates_pass']
            or set(second['failed_checks'])!={'beats_equal_budget_control','every_source_whole_volume_diversity_preserved'}
            or first['protocol_sha256']!=sha(a.trial/'PROTOCOL.json') or second['protocol_sha256']!=sha(a.trial/'PROTOCOL.json')
            or list(a.trial.glob('evaluation_audit_seed*')) or (a.trial/'CLOSED_AUDIT_PROTOCOL.json').exists()):
        raise RuntimeError('Completed two-seed outcome and still-closed audit required')
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json',{'status':'REGISTERED_BEFORE_FIXED_SEED_COMPONENT_DIAGNOSIS',
        'hashes':dependencies(a),'sources':spec['splits']['fit'][1::2],
        'paired_arms':PAIRED_ARMS,'generated_arms':GENERATED_ARMS,'generated_variants':[0,1],
        'optimizer_updates':0,'coefficient_fits':0,'scale_search':False,
        'replacements':'Both native seeds and matched controls; exchange paired residuals, remove either residual, replace21 inner core or outer branch by20, replace21 shared intensity by its own matched control. No averaging, refitting or warm start.',
        'assertions':'Checkpoint tensors unchanged; every residual-only edit keeps generated/gate<=0 outputs exact; inner-core edit keeps gate<=0 exact; outer edit keeps gate>=0 exact. Original protection and single cap for all arms.',
        'measurements':'Paired original AE/AE+boundary objective and global/boundary/outer L1 with inner/outer/protected contributions. Generated per-source median ASD/HD95/background and two-variant whole/band/interior diversity. Cross-seed same-input comparisons only.',
        'decision':'Locate seed-sensitive component and distinguish residual usefulness from core/strong-control changes; counterfactual improvements alone do not prove a trainable fix.',
        'limits':'Original16fit-check, seen by both models. No tune/audit images, clinical proof, null-condition screen, weight export, candidate selection or promotion. MRI targets used for scoring only.'})


def run(a):
    shared.setup();architecture.install(a.trial);spec=protocol(a.trial)
    reg=json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes']!=dependencies(a) or (a.out/'RESULT.json').exists():raise RuntimeError('Registration changed or result exists')
    first=checkpoint(a,'B3_boundary',20260920);second=checkpoint(a,'B3_boundary',20260921)
    controls={f'control{s%100}':checkpoint(a,'B1_original',s) for s in [20260920,20260921]}
    states=recombine(first,second,controls['control21']);states.update(controls)
    ae=shared.base_model(a);head=tail_model(ae);del ae
    models={name:architecture.PairedIntensityAdapter(head).eval() for name in states}
    for name,model in models.items():model.delta.load_state_dict(states[name])
    snapshots={name:{k:v.detach().clone() for k,v in model.state_dict().items()} for name,model in models.items()}
    cache=generated.cache_records(a);rows={'paired':{n:[] for n in PAIRED_ARMS},'generated':{n:[] for n in GENERATED_ARMS}}
    paired_differences=[];generated_differences=[]
    for number,source in enumerate(reg['sources'],1):
        item=shared.cache_item(spec,source,'fit');gate=architecture.transport.transport_gate(item)
        feature=item['features'][None].cuda();gn=gate[0,0].cpu().numpy()
        target=item['target'][0].numpy();boundary=item['boundary'][0].numpy().astype(bool);outer=item['outer_band'].numpy().astype(bool)
        reference,_=otsu_contour(target);batch={k:item[k][None].cuda().float() for k in ['target','lesion','boundary','far','interior']}
        with torch.no_grad():
            paired={'B0':torch.tanh(head(feature))}
            paired.update({n:m(feature,gate,purpose='paired') for n,m in models.items()})
            def protect(output,base):
                if (not torch.isfinite(output).all() or not torch.equal(output[gate==0],base[gate==0])
                        or float((abs(output-base)-.15*abs(gate)).max())>1e-6):raise RuntimeError('Protection/cap failed')
            for name,pred in paired.items():
                protect(pred,paired['B0']);metrics=measure(pred[0,0].cpu().numpy(),target,boundary,outer,gn,reference)
                original,_=full_loss(pred,batch,'B1_original');bl=roi_mean(abs(pred-batch['target']),batch['boundary'])
                metrics.update(original_objective=float(original),photo_objective=float(original+bl));rows['paired'][name].append(metrics)
            for name,base in [('seed21_residual20','seed21'),('seed20_residual21','seed20'),('seed21_zero_residual','seed21'),('seed20_zero_residual','seed20'),('seed21_inner_core20','seed21')]:
                if not torch.equal(paired[name][gate<=0],paired[base][gate<=0]):raise RuntimeError('Inner/residual edit leaked outside')
            if not torch.equal(paired['seed21_outer20'][gate>=0],paired['seed21'][gate>=0]):raise RuntimeError('Outer edit leaked inside')
            gen=generated.generated_item(a,spec,source,cache);arrays={n:[] for n in GENERATED_ARMS}
            for variant in [0,1]:
                gf=gen['features'][variant:variant+1].cuda();base=torch.tanh(head(gf))
                outputs={'B0':base};outputs.update({n:models[n](gf,gate,purpose='generated') for n in GENERATED_ARMS if n!='B0'})
                for name,parent in [('seed21_residual20','seed21'),('seed20_residual21','seed20'),('seed21_zero_residual','seed21'),('seed20_zero_residual','seed20')]:
                    if not torch.equal(models[name](gf,gate,purpose='generated'),outputs[parent]):raise RuntimeError('Residual edit leaked into generation')
                if not torch.equal(outputs['seed21_inner_core20'][gate<=0],outputs['seed21'][gate<=0]):raise RuntimeError('Generated inner edit leaked')
                if not torch.equal(outputs['seed21_outer20'][gate>=0],outputs['seed21'][gate>=0]):raise RuntimeError('Generated outer edit leaked')
                for name,value in outputs.items():protect(value,base);arrays[name].append(value[0,0].cpu().numpy())
            mask=gn!=0;inside=item['interior'][0].numpy().astype(bool)
            diffs={name:abs(x[0]-x[1]) for name,x in arrays.items()}
            for name,values in arrays.items():
                metrics=[measure(x,target,boundary,outer,gn,reference) for x in values]
                result={k:float(np.median([x[k] for x in metrics])) for k in metrics[0]}
                for label,region in [('whole',np.ones_like(mask)),('band',mask),('interior',inside)]:
                    result[label+'_diversity_ratio']=float(diffs[name][region].mean()/max(diffs['B0'][region].mean(),1e-8))
                rows['generated'][name].append(result)
        print(f'SEED COMPONENT DIAGNOSIS {number}/{len(reg["sources"])}',flush=True)
        dump(a.out/'CASES_PRIVATE.json',{'sources':reg['sources'][:number],'metrics':rows,'protocol_sha256':sha(a.out/'PROTOCOL.json')})
    for name,model in models.items():
        if any(not torch.equal(v,snapshots[name][k]) for k,v in model.state_dict().items()):raise RuntimeError('Fixed model changed')
    aggregate={purpose:{name:{key:summarize([v[key] for v in values]) for key in values[0]} for name,values in arms.items()} for purpose,arms in rows.items()}
    ratios={}
    for name,values in rows['paired'].items():
        ratios[name]={}
        for comparator in ['B0','control20','control21','seed20','seed21']:
            ratios[name][comparator]={}
            for metric in ['boundary_l1','global_l1','photo_objective']:
                numerator=np.array([x[metric] for x in values]);denominator=np.array([x[metric] for x in rows['paired'][comparator]])
                delta=numerator-denominator
                ratios[name][comparator][metric]={'median_ratio':float(np.median(numerator/np.maximum(denominator,1e-8))),
                    'better':int((delta < -1e-8).sum()),'worse':int((delta > 1e-8).sum())}
    dump(a.out/'RESULT.json',{'status':'FIT_ONLY_FIXED_TWO_SEED_COMPONENT_DIAGNOSIS','n_sources':len(reg['sources']),
        'optimizer_updates':0,'coefficient_fits':0,'fixed_models_exact':True,'protection_and_cap':'PASS',
        'residual_generated_exclusion_exact':True,'inner_outer_region_exclusion_exact':True,
        'metrics':aggregate,'paired_comparisons':ratios,'protocol_sha256':sha(a.out/'PROTOCOL.json'),
        'limits':reg['limits']})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['register','evaluate'])
    for name in ['asset-root','trial','out','first-independent','second-independent']:parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args();(register if a.mode=='register' else run)(a)
