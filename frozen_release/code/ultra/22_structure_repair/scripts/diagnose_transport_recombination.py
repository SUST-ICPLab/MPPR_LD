"""Fit-only fixed head recombination and spatial-displacement removal."""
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
from diagnose_transport_branch import checkpoint_paths

ARMS = ['B0', 'control07', 'full10', 'intensity07_transport10',
        'intensity07_mean_transport10', 'intensity10_mean_transport10']


def mean_displacement_raw(raw, gate):
    """Keep each side's mean bounded displacement, discard its spatial variation."""
    result = raw.clone()
    for channel, mask in [(0, gate > 0), (1, gate < 0)]:
        if not mask.any():
            raise RuntimeError('Empty side')
        mean = raw[:, channel:channel+1][mask].tanh().mean()
        result[:, channel:channel+1] = torch.atanh(mean.clamp(-1 + 1e-6, 1 - 1e-6))
    return result


def decode_mean_displacement(model, feature, gate):
    handle = model.delta.transport.register_forward_hook(
        lambda module, inputs, output: mean_displacement_raw(output, gate))
    try:
        return model(feature, gate)
    finally:
        handle.remove()


def dependency_hashes(a):
    paths = {'implementation': Path(__file__),
             'branch_helper': Path(__file__).with_name('diagnose_transport_branch.py'),
             'trial_protocol': a.trial / 'PROTOCOL.json',
             **checkpoint_paths(a.trial)}
    return {key: sha(path) for key, path in paths.items()}


def register(a):
    private_path(a.out); transport.install(a.trial)
    spec = protocol(a.trial); a.out.mkdir(exist_ok=False)
    dump(a.out / 'PROTOCOL.json', {
        'status': 'REGISTERED_BEFORE_FIXED_RECOMBINATION',
        'hashes': dependency_hashes(a), 'arms': ARMS,
        'sources': [spec['splits']['fit'][i] for i in FIT_INDICES],
        'generated_variant': 0, 'optimizer_updates': 0,
        'mean_operation': 'For each original gate side separately replace tanh transport predictions by their unweighted spatial mean, computed from inference inputs only. Original model forward/cap/gate unchanged.',
        'combination': 'Copy original repair07 intensity head into trial10 model, keep learned transport head unchanged. No rescaling or parameter search.',
        'limits': 'Adaptive fit-only mechanism diagnostic. Each head previously saw all32 fit sources. No independent validation, tune/audit, training, or candidate promotion. Mean-displacement removal measures spatial information conditionally, not uniform-shift optimality.'})


def run(a):
    shared.setup(); private_path(a.out); transport.install(a.trial)
    spec = protocol(a.trial); reg = json.loads((a.out / 'PROTOCOL.json').read_text())
    if reg['hashes'] != dependency_hashes(a) or (a.out / 'RESULT.json').exists():
        raise RuntimeError('Changed registration or existing result')
    sources = [spec['splits']['fit'][i] for i in FIT_INDICES]
    if sources != reg['sources'] or ARMS != reg['arms']:
        raise RuntimeError('Scope changed')
    ae = shared.base_model(a); models = {}
    for arm, path in checkpoint_paths(a.trial).items():
        ck = torch_read(path)
        if ck['protocol_sha256'] != sha(a.trial / 'PROTOCOL.json') or sha(path) != json.loads((path.parent / 'TRAIN_COMPLETE.json').read_text())['head_sha256']:
            raise RuntimeError('Checkpoint identity mismatch')
        model = transport.TransportAdapter(tail_model(ae)).eval()
        model.delta.load_state_dict(ck['delta_state']); models[arm] = model
    del ae
    combined = copy.deepcopy(models['full'])
    combined.delta.intensity.load_state_dict(models['control07'].delta.intensity.state_dict())
    records = generated.cache_records(a)
    rows = {kind: {arm: [] for arm in ARMS} for kind in ['paired', 'generated']}
    with torch.no_grad():
        for n, source in enumerate(sources, 1):
            item = shared.cache_item(spec, source, 'fit'); gate = transport.transport_gate(item)
            target = item['target'][0].numpy(); lesion = item['lesion'][0].numpy().astype(bool)
            boundary = item['boundary'][0].numpy().astype(bool); outer = item['outer_band'].numpy().astype(bool)
            ref, _ = otsu_contour(target); ref_support = build_anatomical_support(target, lesion)[0].astype(bool)
            gen = generated.generated_item(a, spec, source, records)
            for kind, feature in [('paired', item['features']), ('generated', gen['features'][0])]:
                f = feature[None].cuda(); base = torch.tanh(models['full'].base(f))
                outputs = {'B0': base, 'control07': models['control07'](f, gate),
                           'full10': models['full'](f, gate), 'intensity07_transport10': combined(f, gate),
                           'intensity07_mean_transport10': decode_mean_displacement(combined, f, gate),
                           'intensity10_mean_transport10': decode_mean_displacement(models['full'], f, gate)}
                if not torch.equal(models['full'](f, gate), outputs['full10']):
                    raise RuntimeError('Hook changed full model')
                metrics = {}
                for arm, tensor in outputs.items():
                    if not torch.isfinite(tensor).all() or not torch.equal(tensor[gate == 0], base[gate == 0]) or float((abs(tensor-base)-.15*gate.abs()).max()) > 1e-6:
                        raise RuntimeError('Protection/cap/finite failed')
                    array = tensor[0, 0].cpu().numpy(); contour, _ = otsu_contour(array)
                    metrics[arm] = {
                        'boundary_l1': float(abs(array-target)[boundary].mean()),
                        'outer_l1': float(abs(array-target)[outer].mean()),
                        'asd': compare_contours(contour, ref)['independent_asd_vox'],
                        'support_absdelta': float(abs(build_anatomical_support(array, lesion)[0].astype(bool).mean()-ref_support.mean()))}
                for arm, values in metrics.items():
                    row = dict(values)
                    for ref_arm in ['B0', 'full10', 'control07']:
                        row.update({key+'_ratio_vs_'+ref_arm: value/max(metrics[ref_arm][key], 1e-8) for key, value in values.items()})
                    rows[kind][arm].append(row)
            dump(a.out / 'CASES_PRIVATE.json', {'sources': sources[:n], 'metrics': rows})
            print(f'RECOMBINATION {n}/{len(sources)}', flush=True)
    dump(a.out / 'RESULT.json', {
        'status': 'FIT_ONLY_FIXED_RECOMBINATION', 'n_fit_sources': len(sources),
        'optimizer_updates': 0, 'generated_variant': 0,
        'metrics': {kind: {arm: summarize(values) for arm, values in arms.items()} for kind, arms in rows.items()},
        'protection_and_cap': 'PASS_ALL_ARMS_ALL_SOURCES',
        'protocol_sha256': sha(a.out / 'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'out']:
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); (register if a.mode == 'register' else run)(a)
