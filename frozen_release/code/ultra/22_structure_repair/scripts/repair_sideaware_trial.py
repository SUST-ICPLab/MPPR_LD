"""Bounded inner/outer decoder adapter; reuses the unchanged repair02 runner.

The explicit runtime hooks swap only the adapter and gate representation.
Training targets, optimizer budget and all evaluation screens remain unchanged.
"""
import argparse
import copy
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import torch
import repair_gated_trial as runner
from repair_decoder_trial import protocol,private_path,torch_read
from server_diagnosis import dump,sha


class SideAwareAdapter(torch.nn.Module):
    def __init__(self,base_head):
        super().__init__()
        self.base=copy.deepcopy(base_head).requires_grad_(False)
        self.delta=torch.nn.Conv3d(base_head.in_channels,2,base_head.kernel_size,
            padding=base_head.padding,bias=True).to(device=base_head.weight.device,dtype=base_head.weight.dtype)
        torch.nn.init.zeros_(self.delta.weight);torch.nn.init.zeros_(self.delta.bias)

    def forward(self,feature,signed_gate):
        base=torch.tanh(self.base(feature))
        raw=self.delta(feature)
        selected=torch.where(signed_gate>0,raw[:,0:1],raw[:,1:2])
        correction=.15*torch.tanh(selected/.15)
        changed=(base+signed_gate.abs()*correction).clamp(-1,1)
        return torch.where(signed_gate!=0,changed,base)


_unsigned_gate=runner.gate_tensor
_gate_cache={}


def signed_gate(item):
    key=item['source']
    if key not in _gate_cache:
        gate=_unsigned_gate(item)
        envelope=item['envelope'][None,None].to(device=gate.device,dtype=torch.bool)
        _gate_cache[key]=torch.where(envelope,gate,-gate)
    return _gate_cache[key]


def install():
    runner.BoundaryAdapter=SideAwareAdapter
    runner.gate_tensor=signed_gate


def prepare(a):
    previous=protocol(a.previous_trial)
    prior_selection=json.loads((a.previous_trial/'SELECTION.json').read_text())
    if prior_selection['selected'] is not None:raise RuntimeError('Previous branch did not fail selection')
    # Reuse the original cache/split registration; never carry a tuned checkpoint.
    a.parent_trial=Path(previous['parent_trial'])
    runner.prepare(a)
    spec=protocol(a.trial)
    spec.update(status='REGISTERED_BEFORE_SIDEAWARE_TRAINING_AFTER_FIT_RESIDUAL_DIAGNOSIS',
        module='Frozen AE plus 1298-parameter two-output Conv3d; separate inner/outer corrections; same protected voxels and amplitude cap',
        parameter_count=1298,
        gate='Signed repair02 permission gate: positive inside source envelope, negative outside, zero in protected regions. Absolute strength unchanged.',
        rationale='repair02 fit-only analysis found similar negative corrections inside/outside, inner error increase, and negligible amplitude saturation. Separate outputs isolate these competing corrections.',
        previous_trial_protocol_sha256=sha(a.previous_trial/'PROTOCOL.json'),
        previous_trial_selection_sha256=sha(a.previous_trial/'SELECTION.json'),
        shared_runner_sha256=sha(Path(runner.__file__)),
        sideaware_implementation_sha256=sha(Path(__file__)),
        selection='Identical original and expanded margins; B3 must beat same two-output architecture B1. No additional epochs, learning-rate search, or tuned checkpoint warm start.',
        scope='Same fit/tune/audit assignments; tune reused adaptively, no independent generalization claim; audit stays closed.')
    dump(a.trial/'PROTOCOL.json',spec)
    cache=json.loads((a.trial/'CACHE_COMPLETE.json').read_text())
    cache['protocol_sha256']=sha(a.trial/'PROTOCOL.json');dump(a.trial/'CACHE_COMPLETE.json',cache)


def train(a):
    runner.train(a)
    path=a.trial/f'{a.arm}_seed{a.seed}'
    ck=torch_read(path/'head.pt')
    count=sum(t.numel() for t in ck['delta_state'].values())
    if count!=1298:raise RuntimeError('Side-aware parameter count mismatch')
    # Shared runner reports its original 649-param architecture; replace that
    # descriptive field with the measured checkpoint count before exposing return.
    report=json.loads((path/'TRAIN_COMPLETE.json').read_text())
    report.update(head_parameters=count,sideaware_implementation_sha256=sha(Path(__file__)))
    dump(path/'TRAIN_COMPLETE.json',report)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','train','evaluate','select'])
    for name in ['asset-root','trial']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--previous-trial',type=Path);p.add_argument('--arm',choices=runner.ARMS)
    p.add_argument('--seed',type=int,default=20260920);p.add_argument('--split',choices=['tune','audit'],default='tune')
    a=p.parse_args();private_path(a.trial)
    if a.mode=='prepare':prepare(a);return
    spec=protocol(a.trial)
    if sha(Path(__file__))!=spec['sideaware_implementation_sha256'] or sha(Path(runner.__file__))!=spec['shared_runner_sha256']:
        raise RuntimeError('Registered implementation changed')
    install()
    if a.mode=='train':train(a)
    else:getattr(runner,a.mode)(a)


if __name__=='__main__':main()
