"""Learnable intensity plus normal-transport adapter, fixed-budget trial."""
import argparse
import copy
import json
import shutil
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import torch
import torch.nn.functional as F
import repair_generated_trial as generated
import repair_separated_trial as separated
import repair_geometry_trial as geometry
import repair_gated_trial as shared
from repair_decoder_trial import protocol,private_path,torch_read,tail_model
from server_diagnosis import dump,sha
from repair_sideaware_trial import signed_gate
import repair_sideaware_trial as side
from diagnose_edge_position import normal_field

PARAMETERS=2704

def transport_gate(item):
    gate=signed_gate(item)
    gate.transport_normal=torch.from_numpy(normal_field(item['envelope'].numpy())).to(gate.device)[None]
    return gate

class TransportDelta(torch.nn.Module):
    def __init__(self,channels,kernel,padding):
        super().__init__()
        self.intensity=torch.nn.Conv3d(channels,2,kernel,padding=padding)
        self.transport=torch.nn.Conv3d(channels,2,kernel,padding=padding)
        torch.nn.init.zeros_(self.intensity.weight);torch.nn.init.zeros_(self.intensity.bias)
        torch.nn.init.zeros_(self.transport.weight);torch.nn.init.zeros_(self.transport.bias)

class TransportAdapter(torch.nn.Module):
    def __init__(self,base_head):
        super().__init__();self.base=copy.deepcopy(base_head).requires_grad_(False)
        self.delta=TransportDelta(base_head.in_channels+1,base_head.kernel_size,base_head.padding).to(device=base_head.weight.device,dtype=base_head.weight.dtype)

    @staticmethod
    def normal(gate):
        if not hasattr(gate,'transport_normal'):raise RuntimeError('Source support normal required')
        return gate.transport_normal

    def forward(self,feature,gate):
        base=torch.tanh(self.base(feature));x=torch.cat([feature,gate],1)
        raw_i=self.delta.intensity(x); raw_t=self.delta.transport(x)
        selected_i=torch.where(gate>0,raw_i[:,:1],raw_i[:,1:2]);selected_t=torch.where(gate>0,raw_t[:,:1],raw_t[:,1:2])
        b,_,d,h,w=base.shape; zz,yy,xx=torch.meshgrid(torch.arange(d,device=base.device),torch.arange(h,device=base.device),torch.arange(w,device=base.device),indexing='ij')
        grid=torch.stack([(xx/(w-1)*2-1),(yy/(h-1)*2-1),(zz/(d-1)*2-1)],-1).unsqueeze(0).expand(b,-1,-1,-1,-1)
        normal=self.normal(gate); disp=torch.tanh(selected_t)*normal
        offset=torch.stack([disp[:,2]/max(w-1,1)*2,disp[:,1]/max(h-1,1)*2,disp[:,0]/max(d-1,1)*2],-1)
        warped=F.grid_sample(base,grid+offset,mode='bilinear',padding_mode='border',align_corners=True)
        zero_warp=F.grid_sample(base,grid,mode='bilinear',padding_mode='border',align_corners=True)
        total=selected_i+(warped-zero_warp)
        changed=(base+gate.abs()*.15*torch.tanh(total/.15)).clamp(-1,1)
        return torch.where(gate!=0,changed,base)

def install(trial):
    spec=protocol(trial)
    if spec['transport_implementation_sha256']!=sha(Path(__file__)):raise RuntimeError('Transport implementation changed')
    if spec['normal_helper_sha256']!=sha(Path(__file__).with_name('diagnose_edge_position.py')):raise RuntimeError('Normal helper changed')
    separated.install(trial);geometry.GeometryAdapter=TransportAdapter;shared.BoundaryAdapter=TransportAdapter
    side.signed_gate=transport_gate;generated.signed_gate=transport_gate;shared.gate_tensor=transport_gate

def prepare(a):
    private_path(a.trial);separated.install(a.previous_trial);old=protocol(a.previous_trial)
    if json.loads((a.previous_trial/'SELECTION.json').read_text())['selected'] is not None:raise RuntimeError('Previous trial passed')
    a.trial.mkdir(exist_ok=False);spec=copy.deepcopy(old);source=a.previous_trial/'B3_boundary_seed20260920'
    spec.update(status='REGISTERED_BEFORE_TRANSPORT_ADAPTER_TRAINING',parameter_count=PARAMETERS,
        transport_implementation_sha256=sha(Path(__file__)),
        normal_helper_sha256=sha(Path(__file__).with_name('diagnose_edge_position.py')),
        normal_input='Unit normal from signed Euclidean distance of original support envelope; same source-support condition, no reference intensities.',
        transport_limit='tanh raw displacement, at most one working voxel; trilinear shifted sample minus zero-shift sample ensures exact initial identity; intensity raw and transport delta combined before single 0.15 tanh cap.',
        module='Frozen AE plus two zero-initialized 25->2 Conv3d heads: intensity correction and differentiable normal transport. Total 2704 parameters.',
        initialization='Both heads zero initialized; initial output exactly frozen baseline.',
        arm_meaning={'B1_original':'Exact repair07 B3 intensity head copied; transport head zero.', 'B3_boundary':'Same architecture and losses, intensity plus normal transport heads trained from zero.'},
        rationale='Matched transport prediction diagnosed complementary generated ASD improvement. Test learnability with inference-time signed distance normal and one cumulative intensity cap.',
        control_reuse={'source_trial':str(a.previous_trial.resolve()),'source_trial_protocol_sha256':sha(a.previous_trial/'PROTOCOL.json'),'source_arm':'B3_boundary','source_head_sha256':sha(source/'head.pt'),'mapping':'Old 2-output intensity weights copied to intensity head; transport head exact zero.'},
        previous_trial_protocol_sha256=sha(a.previous_trial/'PROTOCOL.json'),previous_trial_selection_sha256=sha(a.previous_trial/'SELECTION.json'),
        budget_note='Both arms 192 optimizer updates and same source/variant order; candidate has 2704 parameters versus historically optimized 1352 in control. FLOPs differ.',
        selection='All original and expanded gates unchanged; paired boundary must improve >=5% versus reused repair07 control. No audit or second seed on failure.')
    dump(a.trial/'PROTOCOL.json',spec)
    for name in ['CACHE_COMPLETE.json','GENERATED_CACHE_COMPLETE.json']:
        rec=json.loads((a.previous_trial/name).read_text());rec['protocol_sha256']=sha(a.trial/'PROTOCOL.json');dump(a.trial/name,rec)
    dest=a.trial/'B1_original_seed20260920';dest.mkdir();ck=torch_read(source/'head.pt')
    if ck['protocol_sha256']!=sha(a.previous_trial/'PROTOCOL.json'):raise RuntimeError('Control provenance mismatch')
    oldw=ck['delta_state'];new={'intensity.weight':oldw['weight'].clone(),'intensity.bias':oldw['bias'].clone(),
        'transport.weight':torch.zeros_like(oldw['weight']),'transport.bias':torch.zeros_like(oldw['bias'])}
    ck.update(delta_state=new,arm='B1_original',protocol_sha256=sha(a.trial/'PROTOCOL.json'),source_checkpoint_sha256=sha(source/'head.pt'));torch.save(ck,dest/'head.pt');shutil.copyfile(source/'TRAIN_LOG.csv',dest/'TRAIN_LOG.csv')
    done=json.loads((source/'TRAIN_COMPLETE.json').read_text());done.update(head_parameters=PARAMETERS,historically_optimized_parameters=1352,new_optimizer_updates=0,head_sha256=sha(dest/'head.pt'),reused_control=True,transport_head_exact_zero=True,source_checkpoint_sha256=sha(source/'head.pt'));dump(dest/'TRAIN_COMPLETE.json',done)

def smoke(a):
    install(a.trial);generated.smoke(a)
    spec=protocol(a.trial);ae=shared.base_model(a);model=TransportAdapter(tail_model(ae));del ae
    path=a.trial/'B1_original_seed20260920/head.pt';model.delta.load_state_dict(torch_read(path)['delta_state'])
    source=Path(spec['control_reuse']['source_trial'])/'B3_boundary_seed20260920/head.pt'
    if sha(source)!=spec['control_reuse']['source_head_sha256']:raise RuntimeError('Control source changed')
    old=torch_read(source)['delta_state'];maximum=0.
    with torch.no_grad():
        for source in spec['splits']['fit'][:4]:
            item=shared.cache_item(spec,source,'fit');g=transport_gate(item);f=item['features'][None].cuda()
            raw=F.conv3d(torch.cat([f,g],1),old['weight'].cuda(),old['bias'].cuda(),padding=1)
            selected=torch.where(g>0,raw[:,:1],raw[:,1:2]);base=torch.tanh(model.base(f))
            expected=torch.where(g!=0,(base+g.abs()*.15*torch.tanh(selected/.15)).clamp(-1,1),base)
            maximum=max(maximum,float(abs(model(f,g)-expected).max()))
    if maximum!=0:raise RuntimeError('Control parity failed')
    dump(a.trial/'TRANSPORT_CONTROL_PARITY.json',{'status':'PASS_CONTROL_PARITY','fit_sources':4,'maxabs':maximum,'protocol_sha256':sha(a.trial/'PROTOCOL.json')})

def train(a):
    if a.arm!='B3_boundary':raise RuntimeError('Control is reused')
    parity=json.loads((a.trial/'TRANSPORT_CONTROL_PARITY.json').read_text())
    if parity['protocol_sha256']!=sha(a.trial/'PROTOCOL.json') or parity['maxabs']!=0:raise RuntimeError('Control parity missing')
    install(a.trial);generated.train(a);path=a.trial/f'{a.arm}_seed{a.seed}'/'TRAIN_COMPLETE.json';done=json.loads(path.read_text());done.update(head_parameters=PARAMETERS,transport_implementation_sha256=sha(Path(__file__)));dump(path,done)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','smoke','train','evaluate','select'])
    for name in ['asset-root','trial']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--previous-trial',type=Path);p.add_argument('--arm',choices=shared.ARMS,default='B3_boundary');p.add_argument('--seed',type=int,default=20260920);p.add_argument('--split',choices=['tune','audit'],default='tune');a=p.parse_args();private_path(a.trial)
    if a.mode in ['prepare','smoke','train']:globals()[a.mode](a)
    else:install(a.trial);getattr(shared,a.mode)(a)
