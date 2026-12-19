"""Geometry-input ablation for paired, protected boundary correction.

B1_original is a historical slot name: here it means geometry-ablated control,
with the SAME original-plus-boundary loss as the geometry-informed candidate.
"""
import argparse
import copy
import json
import shutil
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import torch
import repair_gated_trial as runner
import repair_sideaware_trial as side
from repair_decoder_trial import protocol,private_path,torch_read
from server_diagnosis import dump,sha

_training_arm=None
_original_loss=runner.full_loss


class GeometryAdapter(torch.nn.Module):
    def __init__(self,base_head):
        super().__init__()
        self.base=copy.deepcopy(base_head).requires_grad_(False)
        self.delta=torch.nn.Conv3d(base_head.in_channels+1,2,base_head.kernel_size,padding=base_head.padding,
            bias=True).to(device=base_head.weight.device,dtype=base_head.weight.dtype)
        torch.nn.init.zeros_(self.delta.weight);torch.nn.init.zeros_(self.delta.bias)

    def forward(self,feature,signed_gate):
        base=torch.tanh(self.base(feature))
        geometry=torch.zeros_like(signed_gate) if _training_arm=='B1_original' else signed_gate
        raw=self.delta(torch.cat([feature,geometry],dim=1))
        selected=torch.where(signed_gate>0,raw[:,0:1],raw[:,1:2])
        changed=(base+signed_gate.abs()*.15*torch.tanh(selected/.15)).clamp(-1,1)
        return torch.where(signed_gate!=0,changed,base)


def control_loss(pred,batch,arm):
    loss,parts=_original_loss(pred,batch,arm)
    if _training_arm=='B1_original':
        # The shared runner adds this term only for B3; match it for the control.
        loss=loss+runner.roi_mean((pred-batch['target']).abs(),batch['boundary'])
    return loss,parts


def install(arm=None):
    global _training_arm
    _training_arm=arm
    runner.BoundaryAdapter=GeometryAdapter;runner.gate_tensor=side.signed_gate;runner.full_loss=control_loss


def prepare(a):
    prior=protocol(a.previous_trial);control=protocol(a.control_trial)
    if json.loads((a.previous_trial/'SELECTION.json').read_text())['selected'] is not None:raise RuntimeError('Previous branch not failed')
    if prior['splits']!=control['splits']:raise RuntimeError('Control split mismatch')
    private_path(a.trial);a.trial.mkdir(exist_ok=False)
    spec=copy.deepcopy(control)
    spec.update(status='REGISTERED_BEFORE_GEOMETRY_INPUT_ABLATION',parameter_count=1352,
        module='Frozen AE, two-output Conv3d using 24 decoder features plus 1 signed permission-band geometry channel. 1352 parameters.',
        arms=['B1_original','B3_boundary'],
        arm_meaning={'B1_original':'Geometry-ablated control; historical slot name only, loss includes paired boundary L1',
            'B3_boundary':'Same loss and budget, explicit signed permission-band input to correction predictor'},
        loss={'both':'original decoder-dependent loss + 1.0 paired boundary L1; no added derivative term'},
        rationale='Previously geometry only selected output side and permission strength. Explicitly supply spatial boundary position to the correction predictor; isolate its effect from the loss.',
        geometry_input='Exactly the pre-existing signed source-support-derived permission band, no source MRI intensities or evaluation contour enters inference.',
        geometry_implementation_sha256=sha(Path(__file__)),
        previous_trial_protocol_sha256=sha(a.previous_trial/'PROTOCOL.json'),
        previous_trial_selection_sha256=sha(a.previous_trial/'SELECTION.json'),
        control_reuse={'source_trial_protocol_sha256':sha(a.control_trial/'PROTOCOL.json'),
            'source_arm':'B3_boundary','source_head_sha256':sha(a.control_trial/'B3_boundary_seed20260920/head.pt'),
            'mapping':'Pad 24-input trained kernels with exactly zero geometry-channel kernels. Original weights and prediction mapping unchanged.'},
        selection='Unchanged original and expanded numeric margins. Candidate must beat the same-budget boundary-loss control with geometry input ablated.',
        scope='Same fit/tune/audit; tune remains adaptive exploration; audit still closed.')
    dump(a.trial/'PROTOCOL.json',spec)
    cache=json.loads((a.control_trial/'CACHE_COMPLETE.json').read_text());cache['protocol_sha256']=sha(a.trial/'PROTOCOL.json')
    dump(a.trial/'CACHE_COMPLETE.json',cache)
    source=a.control_trial/'B3_boundary_seed20260920';dest=a.trial/'B1_original_seed20260920';dest.mkdir()
    ck=torch_read(source/'head.pt')
    if ck['protocol_sha256']!=sha(a.control_trial/'PROTOCOL.json'):raise RuntimeError('Control provenance changed')
    w=ck['delta_state']['weight'];new=torch.cat([w,torch.zeros_like(w[:,:1])],dim=1)
    ck['delta_state']['weight']=new;ck['arm']='B1_original';ck['protocol_sha256']=sha(a.trial/'PROTOCOL.json')
    ck['source_checkpoint_sha256']=sha(source/'head.pt');ck['source_arm']='B3_boundary'
    if not torch.equal(new[:,:24],w) or torch.count_nonzero(new[:,24:]):raise RuntimeError('Control kernel mapping failed')
    torch.save(ck,dest/'head.pt');shutil.copyfile(source/'TRAIN_LOG.csv',dest/'TRAIN_LOG.csv')
    done=json.loads((source/'TRAIN_COMPLETE.json').read_text())
    done.update(head_parameters=1352,head_sha256=sha(dest/'head.pt'),reused_control=True,new_optimizer_updates=0,
        source_checkpoint_sha256=sha(source/'head.pt'),source_arm='B3_boundary',geometry_kernel_exact_zero=True)
    dump(dest/'TRAIN_COMPLETE.json',done)


def train(a):
    runner.train(a)
    run=a.trial/f'{a.arm}_seed{a.seed}';ck=torch_read(run/'head.pt')
    count=sum(v.numel() for v in ck['delta_state'].values())
    if count!=1352:raise RuntimeError('Geometry parameter count mismatch')
    if a.arm=='B1_original' and torch.count_nonzero(ck['delta_state']['weight'][:,24:]):raise RuntimeError('Ablated control learned geometry')
    report=json.loads((run/'TRAIN_COMPLETE.json').read_text());report.update(head_parameters=count,
        geometry_implementation_sha256=sha(Path(__file__)))
    dump(run/'TRAIN_COMPLETE.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','train','evaluate','select'])
    for name in ['asset-root','trial']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--previous-trial',type=Path);p.add_argument('--control-trial',type=Path)
    p.add_argument('--arm',choices=runner.ARMS);p.add_argument('--seed',type=int,default=20260920)
    p.add_argument('--split',choices=['tune','audit'],default='tune');a=p.parse_args();private_path(a.trial)
    if a.mode=='prepare':prepare(a)
    else:
        spec=protocol(a.trial)
        for path,key in [(Path(__file__),'geometry_implementation_sha256'),(Path(runner.__file__),'shared_runner_sha256'),
                         (Path(side.__file__),'sideaware_implementation_sha256')]:
            if sha(path)!=spec[key]:raise RuntimeError('Registered implementation changed')
        install(a.arm if a.mode=='train' else None)
        if a.mode=='train':train(a)
        else:getattr(runner,a.mode)(a)
