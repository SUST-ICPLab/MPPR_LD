"""Fit-only removal of the learned nonlinear branch, without refitting."""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
import torch
import repair_nonlinear_trial as nonlinear
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_sideaware_trial import signed_gate
from repair_decoder_trial import protocol,private_path,torch_read,tail_model
from server_diagnosis import dump,sha,build_anatomical_support
from independent_boundary_metrics import otsu_contour,compare_contours
from diagnose_edge_position import FIT_INDICES,summarize


def register(a):
    private_path(a.out);a.out.mkdir(exist_ok=False);nonlinear.install(a.trial);spec=protocol(a.trial)
    dump(a.out/'PROTOCOL.json',{'status':'REGISTERED_BEFORE_NONLINEAR_BRANCH_ABLATION',
        'implementation_sha256':sha(Path(__file__)),'trial_protocol_sha256':sha(a.trial/'PROTOCOL.json'),
        'sources':[spec['splits']['fit'][i] for i in FIT_INDICES],'generated_variant':0,
        'arms':['B0','full','linear_only'], 'optimizer_updates':0,
        'limits':'Post-training component removal without refitting on eight fixed fit sources. Source MRI used only for evaluation. Not a new candidate, capacity bound, or independent anatomical proof.'})


def run(a):
    shared.setup();private_path(a.out);nonlinear.install(a.trial);spec=protocol(a.trial)
    reg=json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['implementation_sha256']!=sha(Path(__file__)) or reg['trial_protocol_sha256']!=sha(a.trial/'PROTOCOL.json'):
        raise RuntimeError('Registration changed')
    if (a.out/'RESULT.json').exists():raise RuntimeError('Refusing overwrite')
    sources=[spec['splits']['fit'][i] for i in FIT_INDICES]
    if sources!=reg['sources']:raise RuntimeError('Scope mismatch')
    ae=shared.base_model(a);model=nonlinear.NonlinearAdapter(tail_model(ae));del ae
    path=a.trial/'B3_boundary_seed20260920/head.pt';ck=torch_read(path)
    if ck['protocol_sha256']!=sha(a.trial/'PROTOCOL.json') or sha(path)!=json.loads((path.parent/'TRAIN_COMPLETE.json').read_text())['head_sha256']:
        raise RuntimeError('Checkpoint changed')
    model.delta.load_state_dict(ck['delta_state']);records=generated.cache_records(a)
    rows={kind:{arm:[] for arm in reg['arms']} for kind in ['paired','generated']};contributions={kind:[] for kind in rows}
    with torch.no_grad():
        for n,source in enumerate(sources,1):
            item=shared.cache_item(spec,source,'fit');gate=signed_gate(item)
            target=item['target'][0].numpy();lesion=item['lesion'][0].numpy().astype(bool)
            boundary=item['boundary'][0].numpy().astype(bool);outer=item['outer_band'].numpy().astype(bool)
            ref,_=otsu_contour(target);ref_support=build_anatomical_support(target,lesion)[0].astype(bool)
            gi=generated.generated_item(a,spec,source,records)
            for kind,feature in [('paired',item['features']),('generated',gi['features'][0])]:
                f=feature[None].cuda();x=torch.cat([f,gate],dim=1);base=torch.tanh(model.base(f))
                linear=model.delta.linear(x);extra=model.delta.output(torch.nn.functional.silu(model.delta.hidden(x)))
                def decode(raw):
                    selected=torch.where(gate>0,raw[:,:1],raw[:,1:2])
                    return torch.where(gate!=0,(base+gate.abs()*.15*torch.tanh(selected/.15)).clamp(-1,1),base)
                full=decode(linear+extra);lin=decode(linear)
                if not torch.equal(full,model(f,gate)):raise RuntimeError('Decomposition parity failed')
                selected_linear=torch.where(gate>0,linear[:,:1],linear[:,1:2]);selected_extra=torch.where(gate>0,extra[:,:1],extra[:,1:2])
                editable=gate!=0
                contributions[kind].append({'raw_extra_absmean':float(selected_extra[editable].abs().mean()),
                    'raw_linear_absmean':float(selected_linear[editable].abs().mean()),
                    'decoded_extra_effect_absmean':float((full-lin)[editable].abs().mean()),
                    'total_correction_absmean':float((full-base)[editable].abs().mean()),
                    'raw_extra_fraction':float(selected_extra[editable].abs().mean()/(selected_extra[editable].abs().mean()+selected_linear[editable].abs().mean()).clamp_min(1e-8))})
                baseline=None;full_metrics=None
                for arm,tensor in [('B0',base),('full',full),('linear_only',lin)]:
                    if not torch.equal(tensor[~editable],base[~editable]):raise RuntimeError('Protection failed')
                    array=tensor[0,0].cpu().numpy();mask,_=otsu_contour(array)
                    values={'boundary_l1':float(abs(array-target)[boundary].mean()),'outer_l1':float(abs(array-target)[outer].mean()),
                        'asd':compare_contours(mask,ref)['independent_asd_vox'],
                        'support_absdelta':float(abs(build_anatomical_support(array,lesion)[0].astype(bool).mean()-ref_support.mean()))}
                    if arm=='B0':baseline=values.copy()
                    if arm=='full':full_metrics=values.copy()
                    values.update({key+'_ratio_vs_B0':value/max(baseline[key],1e-8) for key,value in values.copy().items()})
                    if arm=='linear_only':values.update({key+'_change_vs_full':values[key]-full_metrics[key] for key in full_metrics})
                    rows[kind][arm].append(values)
            dump(a.out/'CASES_PRIVATE.json',{'sources':sources[:n],'metrics':rows,'contributions':contributions})
            print(f'NONLINEAR ABLATION {n}/8',flush=True)
    dump(a.out/'RESULT.json',{'status':'FIT_ONLY_NONLINEAR_COMPONENT_ABLATION','n_fit_sources':8,'optimizer_updates':0,
        'metrics':{kind:{arm:summarize(values) for arm,values in arms.items()} for kind,arms in rows.items()},
        'contributions':{kind:summarize(values) for kind,values in contributions.items()},
        'protocol_sha256':sha(a.out/'PROTOCOL.json'),'limits':reg['limits']})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['register','evaluate'])
    for name in ['asset-root','trial','out']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();(register if a.mode=='register' else run)(a)
