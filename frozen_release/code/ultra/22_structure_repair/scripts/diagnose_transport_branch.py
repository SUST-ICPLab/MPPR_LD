"""Fixed fit-only component removal from frozen trial10; no refitting."""
import argparse
import copy
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
import repair_transport_trial as transport
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_decoder_trial import protocol, private_path, torch_read, tail_model
from server_diagnosis import dump, sha, build_anatomical_support
from independent_boundary_metrics import otsu_contour, compare_contours
from diagnose_edge_position import FIT_INDICES, summarize

ARMS = ['B0', 'full', 'intensity_only', 'transport_only', 'control07']


def remove_branch(model, branch):
    result = copy.deepcopy(model).eval()
    with torch.no_grad():
        for parameter in getattr(result.delta, branch).parameters():
            parameter.zero_()
    return result


def checkpoint_paths(trial):
    return {arm: trial / (name + '_seed20260920') / 'head.pt'
            for arm, name in [('full', 'B3_boundary'), ('control07', 'B1_original')]}


def register(a):
    private_path(a.out)
    transport.install(a.trial)
    spec = protocol(a.trial)
    a.out.mkdir(exist_ok=False)
    dump(a.out / 'PROTOCOL.json', {
        'status': 'REGISTERED_BEFORE_TRANSPORT_BRANCH_ABLATION',
        'implementation_sha256': sha(Path(__file__)),
        'trial_protocol_sha256': sha(a.trial / 'PROTOCOL.json'),
        'checkpoint_sha256': {arm: sha(path) for arm, path in checkpoint_paths(a.trial).items()},
        'sources': [spec['splits']['fit'][i] for i in FIT_INDICES],
        'generated_variant': 0, 'arms': ARMS, 'optimizer_updates': 0,
        'limits': 'Post-training branch removal without refitting on eight fixed fit sources. All inference uses original model forward and source support/lesion only. Source MRI only scores outputs. No tune/audit, no candidate promotion, no independent anatomical proof. Removal measures conditional contribution, not separately trained branch potential.'})


def run(a):
    shared.setup()
    private_path(a.out)
    transport.install(a.trial)
    spec = protocol(a.trial)
    reg = json.loads((a.out / 'PROTOCOL.json').read_text())
    if reg['implementation_sha256'] != sha(Path(__file__)) or reg['trial_protocol_sha256'] != sha(a.trial / 'PROTOCOL.json'):
        raise RuntimeError('Registration changed')
    if (a.out / 'RESULT.json').exists():
        raise RuntimeError('Refusing overwrite')
    sources = [spec['splits']['fit'][i] for i in FIT_INDICES]
    if sources != reg['sources'] or reg['arms'] != ARMS:
        raise RuntimeError('Scope mismatch')
    ae = shared.base_model(a)
    models = {}
    for arm, path in checkpoint_paths(a.trial).items():
        ck = torch_read(path)
        done = json.loads((path.parent / 'TRAIN_COMPLETE.json').read_text())
        if ck['protocol_sha256'] != sha(a.trial / 'PROTOCOL.json') or sha(path) != done['head_sha256'] or sha(path) != reg['checkpoint_sha256'][arm]:
            raise RuntimeError('Checkpoint changed')
        model = transport.TransportAdapter(tail_model(ae)).eval()
        model.delta.load_state_dict(ck['delta_state'])
        models[arm] = model
    del ae
    models['intensity_only'] = remove_branch(models['full'], 'transport')
    models['transport_only'] = remove_branch(models['full'], 'intensity')
    identity = remove_branch(models['intensity_only'], 'intensity')
    records = generated.cache_records(a)
    rows = {kind: {arm: [] for arm in ARMS} for kind in ['paired', 'generated']}
    contributions = {kind: [] for kind in rows}
    with torch.no_grad():
        for n, source in enumerate(sources, 1):
            item = shared.cache_item(spec, source, 'fit')
            gate = transport.transport_gate(item)
            target = item['target'][0].numpy()
            lesion = item['lesion'][0].numpy().astype(bool)
            boundary = item['boundary'][0].numpy().astype(bool)
            outer = item['outer_band'].numpy().astype(bool)
            ref, _ = otsu_contour(target)
            ref_support = build_anatomical_support(target, lesion)[0].astype(bool)
            gi = generated.generated_item(a, spec, source, records)
            for kind, feature in [('paired', item['features']), ('generated', gi['features'][0])]:
                f = feature[None].cuda()
                base = torch.tanh(models['full'].base(f))
                if not torch.equal(identity(f, gate), base):
                    raise RuntimeError('Zero-branch identity failed')
                outputs = {'B0': base, **{arm: models[arm](f, gate) for arm in ARMS[1:]}}
                x = torch.cat([f, gate], 1)
                raw_i = models['full'].delta.intensity(x)
                raw_t = models['full'].delta.transport(x)
                selected_i = torch.where(gate > 0, raw_i[:, :1], raw_i[:, 1:2])
                selected_t = torch.where(gate > 0, raw_t[:, :1], raw_t[:, 1:2])
                editable = gate != 0
                c = {'raw_intensity_absmean': float(selected_i[editable].abs().mean()),
                     'displacement_absmean_vox': float(selected_t[editable].tanh().abs().mean()),
                     'displacement_absmax_vox': float(selected_t[editable].tanh().abs().max()),
                     'transport_removal_effect_absmean': float((outputs['full'] - outputs['intensity_only'])[editable].abs().mean()),
                     'intensity_removal_effect_absmean': float((outputs['full'] - outputs['transport_only'])[editable].abs().mean()),
                     'total_correction_absmean': float((outputs['full'] - base)[editable].abs().mean()),
                     'intensity_only_vs_control_absmean': float((outputs['intensity_only'] - outputs['control07'])[editable].abs().mean())}
                for label, mask in [('inner', gate > 0), ('outer', gate < 0)]:
                    c[label + '_displacement_absmean_vox'] = float(selected_t[mask].tanh().abs().mean())
                    c[label + '_positive_displacement_fraction'] = float((selected_t[mask] > 0).float().mean())
                contributions[kind].append(c)
                values_by_arm = {}
                for arm, tensor in outputs.items():
                    if not torch.isfinite(tensor).all() or not torch.equal(tensor[~editable], base[~editable]):
                        raise RuntimeError('Finite/protection failed')
                    if float((abs(tensor - base) - .15 * gate.abs()).max()) > 1e-6:
                        raise RuntimeError('Cumulative cap failed')
                    array = tensor[0, 0].cpu().numpy()
                    mask, _ = otsu_contour(array)
                    values_by_arm[arm] = {
                        'boundary_l1': float(abs(array - target)[boundary].mean()),
                        'outer_l1': float(abs(array - target)[outer].mean()),
                        'asd': compare_contours(mask, ref)['independent_asd_vox'],
                        'support_absdelta': float(abs(build_anatomical_support(array, lesion)[0].astype(bool).mean() - ref_support.mean()))}
                for arm, values in values_by_arm.items():
                    row = dict(values)
                    for reference in ['B0', 'full', 'control07']:
                        row.update({key + '_ratio_vs_' + reference: value / max(values_by_arm[reference][key], 1e-8) for key, value in values.items()})
                    rows[kind][arm].append(row)
            dump(a.out / 'CASES_PRIVATE.json', {'sources': sources[:n], 'metrics': rows, 'contributions': contributions})
            print(f'TRANSPORT ABLATION {n}/{len(sources)}', flush=True)
    dump(a.out / 'RESULT.json', {
        'status': 'FIT_ONLY_TRANSPORT_COMPONENT_ABLATION', 'n_fit_sources': len(sources),
        'optimizer_updates': 0, 'generated_variant': 0,
        'metrics': {kind: {arm: summarize(values) for arm, values in arms.items()} for kind, arms in rows.items()},
        'contributions': {kind: summarize(values) for kind, values in contributions.items()},
        'protection_and_cap': 'PASS_ALL_ARMS_ALL_SOURCES',
        'protocol_sha256': sha(a.out / 'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'out']:
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    (register if a.mode == 'register' else run)(a)
