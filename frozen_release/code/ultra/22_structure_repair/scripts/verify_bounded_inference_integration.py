"""Verify native inference only after both19 seeds pass the closed audit.

Four fixed fit sources, paired and both lesion/null variants; exact output
parity with the evaluated native adapter, no quality fitting or promotion.
"""
import argparse,hashlib,json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
import torch
import repair_bounded_diversity_trial as candidate
import audit_bounded_diversity as audit_entry
from structure_repair_inference import StructureRepairDecoder,condition_geometry
from repair_decoder_trial import protocol,private_path,torch_read
from server_diagnosis import sha,dump,upsample_blocks


def require_complete(a):
    candidate.install(a.trial);audit_entry.check(a)
    completed=json.loads((a.trial/'CLOSED_AUDIT_COMPLETE.json').read_text())
    if not completed['all_gates_pass'] or completed['primary_seed']!=20260920:
        raise RuntimeError('Both closed audit seeds must pass')
    if json.loads(a.audit_exit.read_text())['exit_code']!=0:
        raise RuntimeError('Closed audit pipeline not complete')
    for seed in [20260920,20260921]:
        record=json.loads((a.independent_dir/f'REPAIR19_AUDIT_INDEPENDENT_SEED{seed}.json').read_text())
        if (record['seed']!=seed or record['protocol_sha256']!=sha(a.trial/'PROTOCOL.json')
                or not record['audit_seed_all_gates_pass'] or record['failed_checks']):
            raise RuntimeError('Independent closed audit recomputation required')


def dependencies(a):
    files={'implementation':Path(__file__),'inference':Path(__file__).with_name('structure_repair_inference.py'),
        'protocol':a.trial/'PROTOCOL.json','head':a.trial/'B3_boundary_seed20260920/head.pt',
        'closed_audit':a.trial/'CLOSED_AUDIT_COMPLETE.json','audit_exit':a.audit_exit}
    files.update({str(seed):a.independent_dir/f'REPAIR19_AUDIT_INDEPENDENT_SEED{seed}.json' for seed in [20260920,20260921]})
    return {name:sha(path) for name,path in files.items()}


def register(a):
    private_path(a.out);require_complete(a);spec=protocol(a.trial)
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json',dict(status='REGISTERED_BEFORE_REAL_INFERENCE_PARITY',hashes=dependencies(a),
        primary_seed=20260920,sources=spec['splits']['fit'][:4],
        inputs=['paired','lesion0','lesion1','null0','null1'],optimizer_updates=0,
        acceptance='Exact signed gate/normal and complete output equality with the original evaluated native adapter; paired cached feature parity; unchanged input latents/support/lesion and frozen parameters; original Q/low <=1e-5 and protected/cap checks.',
        limits='Integration consistency on4 historical fit cases, not new quality/anatomical/generalization evidence. Combined historical train/val archive is deserialized; only these4 train sources are evaluated. No formal model replacement.'))


def state_digest(model):
    digest=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        digest.update(name.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest().upper()


def evaluate(a):
    require_complete(a);candidate.shared.setup();spec=protocol(a.trial)
    reg=json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes']!=dependencies(a) or (a.out/'RESULT.json').exists():raise RuntimeError('Changed identity or existing result')
    base=a.asset_root/'code/ultra'
    lp=base/'16c_multiscale_latent_diffusion/dataset/step16c_multiscale_latents.pt'
    gp=base/'20_generation_parameter_evaluation/outputs/step20_new_synthetic_v1/new_synthetic_latents.pt'
    if sha(lp)!=spec['hashes']['latent'] or sha(gp)!=spec['generated_payload_sha256']:
        raise RuntimeError('Latent archive changed')
    p=torch_read(lp);g=torch_read(gp)
    if g.get('test_used') is not False or any(m['split']!='train' for m in g['metadata']):raise RuntimeError('Generated scope changed')
    pl={str(m['subject_id']):i for i,m in enumerate(p['metadata']) if m['split']=='train'}
    gl={str(m['subject_id']):i for i,m in enumerate(g['metadata'])}
    mean=p['normalization']['parent']['channel_mean'];std=p['normalization']['parent']['channel_std']
    pm=torch.as_tensor(mean,device='cuda').view(1,2,1,1,1);ps=torch.as_tensor(std,device='cuda').view(1,2,1,1,1)
    ae=candidate.shared.base_model(a);ck=torch_read(a.trial/'B3_boundary_seed20260920/head.pt')
    if ck['protocol_sha256']!=sha(a.trial/'PROTOCOL.json'):raise RuntimeError('Checkpoint identity changed')
    decoder=StructureRepairDecoder(ae,ck['delta_state'])
    reference=candidate.PairedIntensityAdapter(ae.decoder[-2]).eval();reference.delta.load_state_dict(ck['delta_state'])
    initial=state_digest(decoder);rows=[];q=0.;low_error=0.
    with torch.inference_mode():
        for number,source in enumerate(reg['sources'],1):
            item=candidate.shared.cache_item(spec,source,'fit')
            support=item['raw_source_support'].numpy().copy();lesion=item['lesion'][0].numpy().copy()
            before_support=support.copy();before_lesion=lesion.copy()
            gate=candidate.branch.transport.transport_gate(item)
            signed,normal=condition_geometry(support,lesion)
            if not np.array_equal(signed,gate[0,0].cpu().numpy()) or not np.array_equal(normal,gate.transport_normal[0].cpu().numpy()):
                raise RuntimeError('Inference geometry differs from evaluated geometry')
            if not torch.equal(torch.nn.functional.avg_pool3d(torch.from_numpy(support)[None,None].float(),2)[0,0],g['conditions_64'][gl[source],2]):
                raise RuntimeError('Source support not upstream condition')
            i=pl[source];j=gl[source]
            inputs=[('paired','paired',p['low_targets'][i:i+1],p['residual_targets'][i:i+1])]
            inputs += [(branch+str(v),'generated',g[branch+'_generated_low'][j,v:v+1],g[branch+'_generated_residual'][j,v:v+1]) for branch in ['lesion','null'] for v in [0,1]]
            for name,purpose,low,residual in inputs:
                before_low=low.clone();before_residual=residual.clone()
                physical=(upsample_blocks(low)+residual).cuda()*ps+pm
                feature=ae.decoder[:-2](ae.conv_decode(physical))
                if purpose=='paired' and not torch.equal(feature,item['features'][None].cuda()):
                    raise RuntimeError('Paired feature regeneration differs from registered cache')
                expected=reference(feature,gate,purpose=purpose)
                actual,invariants=decoder.decode_multiscale(low,residual,mean,std,support,lesion,purpose=purpose)
                if not torch.equal(expected,actual):raise RuntimeError('Integrated output differs from evaluated native output')
                if not torch.equal(low,before_low) or not torch.equal(residual,before_residual):raise RuntimeError('Input latents changed')
                if not np.array_equal(support,before_support) or not np.array_equal(lesion,before_lesion):raise RuntimeError('Conditions changed')
                q=max(q,invariants['q_blockmean_maxabs']);low_error=max(low_error,invariants['low_preservation_maxabs'])
                rows.append(dict(input=name,output_maxabs=0.,geometry_exact=True,inputs_unchanged=True,**invariants))
            print(f'INFERENCE INTEGRATION {number}/4',flush=True)
    if state_digest(decoder)!=initial or dependencies(a)!=reg['hashes']:raise RuntimeError('Frozen model or evidence changed')
    if any(v.requires_grad for v in decoder.parameters()):raise RuntimeError('Inference parameters not frozen')
    dump(a.out/'RESULT.json',dict(status='PASS_REAL_NATIVE_INFERENCE_INTEGRATION_NOT_PROMOTION',fit_sources=4,
        inputs_checked=len(rows),primary_seed=20260920,output_maxabs=0.,paired_cache_feature_exact=True,
        condition_geometry_exact=True,inputs_unchanged=True,frozen_decoder_exact=True,optimizer_updates=0,
        q_blockmean_maxabs=q,low_preservation_maxabs=low_error,protection_and_cap='PASS',
        protocol_sha256=sha(a.out/'PROTOCOL.json'),head_sha256=sha(a.trial/'B3_boundary_seed20260920/head.pt'),
        steps=rows,limits=reg['limits']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['register','evaluate'])
    for name in ['asset-root','trial','out','independent-dir','audit-exit']:parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args();globals()[a.mode](a)
