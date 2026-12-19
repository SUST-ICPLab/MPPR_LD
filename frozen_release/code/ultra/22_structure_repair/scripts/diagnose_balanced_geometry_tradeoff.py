"""Fixed fit-only decomposition of repair18 geometry/diversity tradeoff.

No fitting, optimizer steps, scaling search, tune/audit images or promotion.
"""
import argparse,json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
import torch
import repair_balanced_core_trial as architecture
from repair_decoder_trial import protocol,private_path,torch_read,tail_model,full_loss,roi_mean
from diagnose_paired_intensity_coupling import measure
from diagnose_edge_position import summarize
from independent_boundary_metrics import otsu_contour
from server_diagnosis import dump,sha,build_anatomical_support

ARMS=['B0','trial17','trial18','inner_intensity17','generated_transport17','outer_intensity17','outer_transport17','generated_inner17']


def recombine(old,current):
    if set(old)!=set(current):raise ValueError('Native state schemas differ')
    clone=lambda state:{k:v.clone() for k,v in state.items()}
    result={'trial17':clone(old),'trial18':clone(current)}
    for name in ARMS[3:]:result[name]=clone(current)
    for suffix in ['weight','bias']:
        for name in ['inner_intensity17','generated_inner17']:
            result[name]['intensity.'+suffix][:1]=old['intensity.'+suffix][:1].clone()
        for name in ['generated_transport17','generated_inner17']:
            key='inner_transport.generated.'+suffix;result[name][key]=old[key].clone()
        result['outer_intensity17']['intensity.'+suffix][1:]=old['intensity.'+suffix][1:].clone()
        key='outer_transport.'+suffix;result['outer_transport17'][key]=old[key].clone()
    return result


def dependencies(a):
    paths={'implementation':Path(__file__),'independent':a.independent}
    for name in ['repair_balanced_core_trial.py','repair_conditioned_residual_trial.py','repair_paired_intensity_trial.py',
                 'diagnose_paired_intensity_coupling.py','diagnose_edge_position.py','server_diagnosis.py','independent_boundary_metrics.py']:
        paths[name]=Path(__file__).with_name(name)
    for label,trial in [('current',a.trial),('previous',a.previous)]:
        for name in ['PROTOCOL.json','SELECTION.json','VERIFICATION.json','SUPPLEMENTAL_SAFETY.json',
                     'B3_boundary_seed20260920/head.pt','B3_boundary_seed20260920/TRAIN_COMPLETE.json']:
            paths[label+'_'+name]=trial/name
    paths['previous_diagnostic']=a.prior_cases
    return {k:sha(p) for k,p in paths.items()}


def register(a):
    private_path(a.out);architecture.install(a.trial);architecture.previous.install(a.previous)
    spec=protocol(a.trial);prior=protocol(a.previous);independent=json.loads(a.independent.read_text())
    if (independent['first_seed_all_gates_pass'] or set(independent['failed_checks'])!={'generated_support_preserved','independent_asd_vox_improved'}
            or independent['protocol_sha256']!=sha(a.trial/'PROTOCOL.json') or prior['splits']!=spec['splits']
            or not json.loads((a.previous/'SELECTION.json').read_text())['selected']
            or (a.trial/'SECOND_SEED_PROTOCOL.json').exists() or (a.trial/'CLOSED_AUDIT_PROTOCOL.json').exists()):
        raise RuntimeError('Completed failed18/first-pass17 and closed second seed/audit required')
    prior_cases=json.loads(a.prior_cases.read_text())
    if prior_cases['sources']!=spec['splits']['fit'][1::2]:raise RuntimeError('Prior16fit source scope differs')
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json',dict(status='REGISTERED_BEFORE_FIXED18_GEOMETRY_DIVERSITY_DECOMPOSITION',
        hashes=dependencies(a),sources=spec['splits']['fit'][1::2],arms=ARMS,variants=[0,1],
        optimizer_updates=0,new_fits=0,scale_search=False,
        replacements='18 fixed native final state with separately replaced17 inner intensity, generated inner transport, outer intensity, outer transport; generated inner pair also checked. All18 paired residual and paired transport retained in replacement arms.',
        measurements='Same paired objective/boundary partitions; generated two-variant median automatic ASD/HD95/background, original support delta and whole/band/interior diversity. Exact prior B0/17 scalar replay where available.',
        invariants='Fixed model snapshots and source hashes unchanged. Generated-only transport leaves paired output exact; inner replacement leaves gate<=0 exact; outer replacement leaves gate>=0 exact. Original cap and protection all arms.',
        decision='Locate geometry retreat among intensity/transport and sides before any change to difference-preservation objective or training rule. No replacement checkpoint exported or selected.',
        limits='Seen fit16, not independent generalization/anatomy. Replacements are associations, not trainability proof. No null-condition response assessment, tune/audit images or clinical quality claim.'))


def load(trial):
    folder=trial/'B3_boundary_seed20260920';ck=torch_read(folder/'head.pt')
    if ck['protocol_sha256']!=sha(trial/'PROTOCOL.json') or sha(folder/'head.pt')!=json.loads((folder/'TRAIN_COMPLETE.json').read_text())['head_sha256']:
        raise RuntimeError('Checkpoint identity differs')
    return ck['delta_state']


def run(a):
    architecture.shared.setup();architecture.install(a.trial);spec=protocol(a.trial)
    reg=json.loads((a.out/'PROTOCOL.json').read_text());prior=json.loads(a.prior_cases.read_text())
    if reg['hashes']!=dependencies(a) or (a.out/'RESULT.json').exists():raise RuntimeError('Identity changed/result exists')
    states=recombine(load(a.previous),load(a.trial))
    ae=architecture.shared.base_model(a);head=tail_model(ae);del ae
    models={n:architecture.PairedIntensityAdapter(head).eval() for n in states}
    for name,model in models.items():model.delta.load_state_dict(states[name])
    snapshots={n:{k:v.clone() for k,v in model.state_dict().items()} for n,model in models.items()}
    rows={p:{n:[] for n in ARMS} for p in ['paired','generated']};cache=architecture.generated.cache_records(a);replay=0.
    for number,source in enumerate(reg['sources'],1):
        item=architecture.shared.cache_item(spec,source,'fit');gate=architecture.branch.transport.transport_gate(item);gn=gate[0,0].cpu().numpy()
        target=item['target'][0].numpy();boundary=item['boundary'][0].numpy().astype(bool);outer=item['outer_band'].numpy().astype(bool)
        lesion=item['lesion'][0].numpy().astype(bool);inside=item['interior'][0].numpy().astype(bool)
        reference,_=otsu_contour(target);support=(build_anatomical_support(target,lesion)[0]>0).mean()
        batch={k:item[k][None].cuda().float() for k in ['target','lesion','boundary','far','interior']}
        with torch.no_grad():
            def outputs(feature,purpose):
                values={'B0':torch.tanh(head(feature))};values.update({n:m(feature,gate,purpose=purpose) for n,m in models.items()})
                for name,pred in values.items():
                    if not torch.isfinite(pred).all() or not torch.equal(pred[gate==0],values['B0'][gate==0]) or float((abs(pred-values['B0'])-.15*abs(gate)).max())>1e-6:
                        raise RuntimeError('Protection/cap failed')
                for n in ['inner_intensity17','generated_transport17','generated_inner17']:
                    if not torch.equal(values[n][gate<=0],values['trial18'][gate<=0]):raise RuntimeError('Inner change leaked')
                for n in ['outer_intensity17','outer_transport17']:
                    if not torch.equal(values[n][gate>=0],values['trial18'][gate>=0]):raise RuntimeError('Outer change leaked')
                if purpose=='paired' and not torch.equal(values['generated_transport17'],values['trial18']):raise RuntimeError('Generated transport leaked into paired')
                return values
            values=outputs(item['features'][None].cuda(),'paired')
            for name,pred in values.items():
                mm=measure(pred[0,0].cpu().numpy(),target,boundary,outer,gn,reference)
                original,_=full_loss(pred,batch,'B1_original');bl=roi_mean(abs(pred-batch['target']),batch['boundary'])
                mm.update(original_objective=float(original),photo_objective=float(original+bl));rows['paired'][name].append(mm)
            gen=architecture.generated.generated_item(a,spec,source,cache);arrays={n:[] for n in ARMS}
            for variant in [0,1]:
                values=outputs(gen['features'][variant:variant+1].cuda(),'generated')
                for n,pred in values.items():arrays[n].append(pred[0,0].cpu().numpy())
            differences={n:abs(x[0]-x[1]) for n,x in arrays.items()}
            for name,values in arrays.items():
                mm=[measure(x,target,boundary,outer,gn,reference) for x in values]
                merged={k:float(np.median([x[k] for x in mm])) for k in mm[0]}
                signed=[float((build_anatomical_support(x,lesion)[0]>0).mean()-support) for x in values]
                merged['support_delta']=float(np.median(signed));merged['support_absdelta']=abs(merged['support_delta'])
                for label,region in [('whole',np.ones_like(gn,dtype=bool)),('band',gn!=0),('interior',inside)]:
                    merged[label+'_diversity_ratio']=float(differences[name][region].mean()/max(differences['B0'][region].mean(),1e-8))
                rows['generated'][name].append(merged)
        for purpose in rows:
            for name,oldname in [('B0','B0'),('trial17','seed20')]:
                old=prior['metrics'][purpose][oldname][number-1]
                for key,value in old.items():replay=max(replay,abs(value-rows[purpose][name][-1][key]))
        if replay!=0:raise RuntimeError('Exact prior17/B0 metric replay failed')
        dump(a.out/'CASES_PRIVATE.json',dict(sources=reg['sources'][:number],metrics=rows,protocol_sha256=sha(a.out/'PROTOCOL.json')))
        print(f'BALANCED GEOMETRY DECOMPOSITION {number}/16',flush=True)
    for name,model in models.items():
        if any(not torch.equal(v,snapshots[name][k]) for k,v in model.state_dict().items()):raise RuntimeError('Fixed model changed')
    if reg['hashes']!=dependencies(a):raise RuntimeError('Source evidence changed')
    comparisons={}
    for purpose,arms in rows.items():
        comparisons[purpose]={}
        metrics=['boundary_l1','global_l1','photo_objective'] if purpose=='paired' else ['asd','hd95','outer_l1','support_absdelta','whole_diversity_ratio']
        for name,values in arms.items():
            comparisons[purpose][name]={}
            for metric in metrics:
                x=np.asarray([r[metric] for r in values]);b=np.asarray([r[metric] for r in arms['trial18']]);delta=x-b
                comparisons[purpose][name][metric]=dict(median_ratio=float(np.median(x/np.maximum(b,1e-8))),
                    decreased=int((delta< -1e-8).sum()),increased=int((delta>1e-8).sum()))
    dump(a.out/'RESULT.json',dict(status='FIT_ONLY_FIXED18_GEOMETRY_DIVERSITY_DECOMPOSITION',n_sources=16,
        optimizer_updates=0,new_fits=0,fixed_models_exact=True,protection_and_cap='PASS',side_and_purpose_exclusion_exact=True,
        prior17_B0_metric_replay_maxabs=replay,metrics={p:{n:summarize(v) for n,v in arms.items()} for p,arms in rows.items()},
        comparisons_vs18=comparisons,protocol_sha256=sha(a.out/'PROTOCOL.json'),cases_sha256=sha(a.out/'CASES_PRIVATE.json'),limits=reg['limits']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['register','evaluate'])
    for name in ['asset-root','trial','previous','independent','prior-cases','out']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();(register if a.mode=='register' else run)(a)
