"""Local nonlinear correction ablation with frozen geometry, targets and gates."""
import argparse
import copy
import json
import shutil
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import torch
import repair_geometry_trial as geometry
import repair_generated_trial as generated
import repair_separated_trial as separated
import repair_gated_trial as shared
from repair_sideaware_trial import signed_gate
from repair_decoder_trial import protocol, private_path, torch_read, tail_model
from server_diagnosis import dump, sha

PARAMETERS = 6778


class NonlinearDelta(torch.nn.Module):
    def __init__(self, channels, kernel, padding):
        super().__init__()
        self.linear = torch.nn.Conv3d(channels, 2, kernel, padding=padding)
        self.hidden = torch.nn.Conv3d(channels, 8, kernel, padding=padding)
        self.output = torch.nn.Conv3d(8, 2, 1)
        torch.nn.init.zeros_(self.linear.weight); torch.nn.init.zeros_(self.linear.bias)
        torch.nn.init.zeros_(self.output.weight); torch.nn.init.zeros_(self.output.bias)

    def forward(self, x):
        return self.linear(x)+self.output(torch.nn.functional.silu(self.hidden(x)))


class NonlinearAdapter(torch.nn.Module):
    def __init__(self, base_head):
        super().__init__()
        self.base = copy.deepcopy(base_head).requires_grad_(False)
        self.delta = NonlinearDelta(base_head.in_channels+1, base_head.kernel_size, base_head.padding).to(
            device=base_head.weight.device, dtype=base_head.weight.dtype)

    def forward(self, feature, gate):
        base = torch.tanh(self.base(feature))
        raw = self.delta(torch.cat([feature, gate], dim=1))
        selected = torch.where(gate > 0, raw[:, :1], raw[:, 1:2])
        changed = (base+gate.abs()*.15*torch.tanh(selected/.15)).clamp(-1, 1)
        return torch.where(gate != 0, changed, base)


def install(trial):
    spec = protocol(trial)
    if spec['nonlinear_implementation_sha256'] != sha(Path(__file__)):
        raise RuntimeError('Nonlinear implementation changed')
    separated.install(trial)
    geometry.GeometryAdapter = NonlinearAdapter
    shared.BoundaryAdapter = NonlinearAdapter


def prepare(a):
    private_path(a.trial); separated.install(a.previous_trial)
    old = protocol(a.previous_trial)
    if json.loads((a.previous_trial/'SELECTION.json').read_text())['selected'] is not None:
        raise RuntimeError('Previous trial not failed')
    a.trial.mkdir(exist_ok=False); spec = copy.deepcopy(old)
    source = a.previous_trial/'B3_boundary_seed20260920'
    spec.update(status='REGISTERED_BEFORE_NONLINEAR_ADAPTER_TRAINING', parameter_count=PARAMETERS,
        nonlinear_implementation_sha256=sha(Path(__file__)),
        module='Frozen AE plus original linear 25->2 Conv3d branch and 25->8 Conv3d, SiLU, 8->2 pointwise nonlinear branch; 6778 adapter parameters.',
        initialization='Zero linear and nonlinear output layers; hidden layer default initialization under registered seed. Initial correction is exactly zero.',
        arm_meaning={'B1_original':'Exact repair07 B3 mapping: trained linear branch, nonlinear output exactly zero; 1352 historically optimized parameters, 6778 serialized wrapper parameters.',
                     'B3_boundary':'Same paired and same-side generated losses; newly initialized nonlinear adapter, all 6778 parameters optimized.'},
        loss={'paired_both':old['loss']['paired_both'], 'generated_both':old['loss']['generated_candidate'],
              'texture_boundary':old['loss']['texture_boundary']},
        control_reuse={'source_trial':str(a.previous_trial.resolve()),
            'source_trial_protocol_sha256':sha(a.previous_trial/'PROTOCOL.json'),
            'source_arm':'B3_boundary', 'source_head_sha256':sha(source/'head.pt'),
            'mapping':'Map old Conv3d weight/bias into linear submodule, new nonlinear output exactly zero.'},
        previous_trial_protocol_sha256=sha(a.previous_trial/'PROTOCOL.json'),
        previous_trial_selection_sha256=sha(a.previous_trial/'SELECTION.json'),
        rationale='Seven screens and one fixed analytic linear diagnostic did not resolve boundary efficacy. Test additional nonlinear prediction ability without changing locality, cap, targets, optimizer budget or acceptance.',
        budget_note='Both arms represent 192 optimizer updates, same source and generated variant schedules. Parameter count and FLOPs intentionally differ; control has 1352 optimized parameters, candidate 6778. Not compute matched.',
        selection='All original and expanded numeric gates unchanged; compare candidate against repair07 linear control. Reused adaptive tune, audit closed unless all gates pass.')
    dump(a.trial/'PROTOCOL.json', spec)
    for name in ['CACHE_COMPLETE.json','GENERATED_CACHE_COMPLETE.json']:
        record = json.loads((a.previous_trial/name).read_text())
        if record['protocol_sha256'] != sha(a.previous_trial/'PROTOCOL.json'): raise RuntimeError('Cache provenance mismatch')
        record['protocol_sha256'] = sha(a.trial/'PROTOCOL.json'); dump(a.trial/name, record)
    dest = a.trial/'B1_original_seed20260920'; dest.mkdir()
    ck = torch_read(source/'head.pt')
    if ck['protocol_sha256'] != sha(a.previous_trial/'PROTOCOL.json'): raise RuntimeError('Control provenance mismatch')
    torch.manual_seed(20260920); delta = NonlinearDelta(25, 3, 1)
    mapped = delta.state_dict(); mapped['linear.weight'] = ck['delta_state']['weight']; mapped['linear.bias'] = ck['delta_state']['bias']
    if torch.count_nonzero(mapped['output.weight']) or torch.count_nonzero(mapped['output.bias']): raise RuntimeError('Nonzero control branch')
    ck.update(delta_state=mapped, arm='B1_original', protocol_sha256=sha(a.trial/'PROTOCOL.json'), source_checkpoint_sha256=sha(source/'head.pt'))
    torch.save(ck, dest/'head.pt'); shutil.copyfile(source/'TRAIN_LOG.csv', dest/'TRAIN_LOG.csv')
    done = json.loads((source/'TRAIN_COMPLETE.json').read_text())
    done.update(head_parameters=PARAMETERS, historically_optimized_parameters=1352, new_optimizer_updates=0,
                head_sha256=sha(dest/'head.pt'), reused_control=True, nonlinear_output_exact_zero=True,
                source_checkpoint_sha256=sha(source/'head.pt'))
    dump(dest/'TRAIN_COMPLETE.json', done)


def smoke(a):
    install(a.trial); generated.smoke(a)
    spec = protocol(a.trial); ae = shared.base_model(a); model = NonlinearAdapter(tail_model(ae)); del ae
    ck = torch_read(a.trial/'B1_original_seed20260920/head.pt'); model.delta.load_state_dict(ck['delta_state'])
    prior = Path(spec['control_reuse']['source_trial'])
    if sha(prior/'PROTOCOL.json') != spec['control_reuse']['source_trial_protocol_sha256'] or sha(prior/'B3_boundary_seed20260920/head.pt') != spec['control_reuse']['source_head_sha256']:
        raise RuntimeError('Source control changed')
    old = torch_read(prior/'B3_boundary_seed20260920/head.pt')['delta_state']
    maximum = 0.
    with torch.no_grad():
        for source in spec['splits']['fit'][:4]:
            item = shared.cache_item(spec, source, 'fit'); gate = signed_gate(item); feature = item['features'][None].cuda()
            raw = torch.nn.functional.conv3d(torch.cat([feature,gate],1), old['weight'].cuda(), old['bias'].cuda(), padding=1)
            base = torch.tanh(model.base(feature)); selected = torch.where(gate>0, raw[:,:1], raw[:,1:2])
            expected = torch.where(gate!=0, (base+gate.abs()*.15*torch.tanh(selected/.15)).clamp(-1,1), base)
            maximum = max(maximum, float(abs(model(feature,gate)-expected).max()))
    if maximum > 1e-6: raise RuntimeError('Control mapping parity failed')
    dump(a.trial/'NONLINEAR_CONTROL_PARITY.json', {'status':'PASS_CONTROL_PARITY', 'fit_sources':4,
        'maxabs':maximum, 'tolerance':1e-6, 'protocol_sha256':sha(a.trial/'PROTOCOL.json')})


def train(a):
    if a.arm != 'B3_boundary': raise RuntimeError('Control uses registered prior checkpoint; do not run paired-only control here')
    install(a.trial)
    parity = json.loads((a.trial/'NONLINEAR_CONTROL_PARITY.json').read_text())
    if parity['protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or parity['maxabs'] > 1e-6: raise RuntimeError('Control parity missing')
    generated.train(a)
    run = a.trial/f'{a.arm}_seed{a.seed}'; ck = torch_read(run/'head.pt')
    count = sum(v.numel() for v in ck['delta_state'].values())
    if count != PARAMETERS: raise RuntimeError('Nonlinear parameter count mismatch')
    done = json.loads((run/'TRAIN_COMPLETE.json').read_text())
    done.update(head_parameters=count, nonlinear_implementation_sha256=sha(Path(__file__)))
    dump(run/'TRAIN_COMPLETE.json', done)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode',choices=['prepare','smoke','train','evaluate','select'])
    for name in ['asset-root','trial']: p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--previous-trial',type=Path); p.add_argument('--arm',choices=shared.ARMS,default='B3_boundary')
    p.add_argument('--seed',type=int,default=20260920); p.add_argument('--split',choices=['tune','audit'],default='tune')
    a=p.parse_args(); private_path(a.trial)
    if a.mode in ['prepare','smoke','train']: globals()[a.mode](a)
    else: install(a.trial); getattr(shared,a.mode)(a)
