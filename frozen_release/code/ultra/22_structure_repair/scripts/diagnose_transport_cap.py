"""Fixed fit-only cap parameterization comparison with identical learned inputs."""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
from scipy import ndimage
import diagnose_transport_prediction as predictor
from diagnose_hybrid_transport import combine
from diagnose_edge_position import summarize
import repair_separated_trial as separated
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_geometry_trial import GeometryAdapter
from repair_sideaware_trial import signed_gate
from repair_decoder_trial import protocol, private_path, torch_read, tail_model
from independent_boundary_metrics import otsu_contour, compare_contours
from server_diagnosis import dump, sha, build_anatomical_support

ARMS = ['B0', 'control07', 'separate_caps_hard_sum', 'raw_sum_tanh', 'raw_sum_hard', 'hard_intensity_only']


def raw_sum_output(base, raw_intensity, warp_delta, strength, mode):
    total = raw_intensity+warp_delta
    limited = .15*np.tanh(total/.15) if mode == 'tanh' else np.clip(total, -.15, .15)
    if mode not in ['tanh', 'hard']: raise ValueError('Unknown cap')
    return np.where(strength > 0, np.clip(base+strength*limited, -1, 1), base).astype(np.float32)


def hashes(a):
    paths = {'implementation': Path(__file__), 'trial': a.trial/'PROTOCOL.json',
             'predictor': Path(predictor.__file__), 'hybrid_helper': Path(__file__).with_name('diagnose_hybrid_transport.py'),
             'transport_protocol': a.transport/'PROTOCOL.json', 'transport_weights': a.transport/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt',
             'control_head': a.trial/'B3_boundary_seed20260920/head.pt'}
    return {k: sha(v) for k, v in paths.items()}


def register(a):
    private_path(a.out); separated.install(a.trial); spec = protocol(a.trial)
    tr = json.loads((a.transport/'PROTOCOL.json').read_text())
    if tr['trial_protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or tr['fit_check'] != spec['splits']['fit'][1::2]:
        raise RuntimeError('Source diagnostic mismatch')
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json', {'status': 'REGISTERED_BEFORE_FIXED_CAP_COMPARISON',
        'hashes': hashes(a), 'sources': tr['fit_check'], 'generated_variant': 0, 'arms': ARMS,
        'optimizer_updates': 0,
        'fixed_predictions': 'Same repair07 raw intensity and same linear ridge transport displacement, each evaluated on same paired/generated features. No source intensities in any correction.',
        'cap_comparison': 'Original hybrid: separately capped intensity and displacement deltas, then hard cumulative cap. Raw sum alternatives: combine raw intensity and uncapped warp difference, then original0.15 tanh or hard cap. Hard intensity-only isolates cap change without transport.',
        'limits': 'Adaptive sixteen fit-check sources reused; no new fitting, weight search, tune/audit, formal selection or anatomy proof. Absolute cumulative limit and protection unchanged. This tests composition of fixed predictions, not trained alternative architectures.'})


def run(a):
    shared.setup(); private_path(a.out); separated.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes'] != hashes(a) or (a.out/'RESULT.json').exists(): raise RuntimeError('Changed registration or existing result')
    if reg['sources'] != spec['splits']['fit'][1::2] or reg['arms'] != ARMS: raise RuntimeError('Scope mismatch')
    tk = torch_read(a.transport/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt')
    if tk['protocol_sha256'] != sha(a.transport/'PROTOCOL.json'): raise RuntimeError('Transport weights identity mismatch')
    weights = tk['weights']['linear_transport']
    ae = shared.base_model(a); model = GeometryAdapter(tail_model(ae)); del ae
    cp = a.trial/'B3_boundary_seed20260920/head.pt'; ck = torch_read(cp)
    if ck['protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or sha(cp) != json.loads((cp.parent/'TRAIN_COMPLETE.json').read_text())['head_sha256']:
        raise RuntimeError('Control identity mismatch')
    model.delta.load_state_dict(ck['delta_state']); records = generated.cache_records(a)
    rows = {kind: {arm: [] for arm in ARMS} for kind in ['paired', 'generated']}
    details = {kind: [] for kind in rows}
    with torch.no_grad():
        for n, source in enumerate(reg['sources'], 1):
            item = shared.cache_item(spec, source, 'fit'); gate = signed_gate(item)
            gn = gate[0, 0].cpu().numpy(); strength = abs(gn); editable = strength > 0
            target = item['target'][0].numpy(); lesion = item['lesion'][0].numpy().astype(bool)
            envelope = item['envelope'].numpy().astype(bool)
            boundary = item['boundary'][0].numpy().astype(bool); outer = item['outer_band'].numpy().astype(bool)
            ref, _ = otsu_contour(target); rs = build_anatomical_support(target, lesion)[0].astype(bool)
            gen = generated.generated_item(a, spec, source, records)
            for kind, feature in [('paired', item['features']), ('generated', gen['features'][0])]:
                f = feature[None].cuda(); base = torch.tanh(model.base(f))[0, 0].cpu().numpy()
                raw = model.delta(torch.cat([f, gate], 1))
                intensity = torch.where(gate > 0, raw[:, :1], raw[:, 1:2])[0, 0].cpu().numpy()
                control = model(f, gate)[0, 0].cpu().numpy()
                if np.max(abs(control-raw_sum_output(base, intensity, np.zeros_like(base), strength, 'tanh'))) > 2e-7:
                    raise RuntimeError('Control decomposition mismatch')
                extras, normal, _ = predictor.geometry_inputs(base, envelope)
                displacement = predictor.predict_displacement(f, gate, extras, weights)
                sampled = ndimage.map_coordinates(base, np.indices(base.shape, dtype=np.float32)+normal*displacement, order=1, mode='nearest', prefilter=False)
                warp_delta = sampled-base
                moved = predictor.warp_prediction(base, normal, displacement, strength)
                images = {'B0': base, 'control07': control,
                          'separate_caps_hard_sum': combine(base, control, moved, strength),
                          'raw_sum_tanh': raw_sum_output(base, intensity, warp_delta, strength, 'tanh'),
                          'raw_sum_hard': raw_sum_output(base, intensity, warp_delta, strength, 'hard'),
                          'hard_intensity_only': raw_sum_output(base, intensity, np.zeros_like(base), strength, 'hard')}
                total = intensity+warp_delta
                details[kind].append({'raw_sum_absmean': float(abs(total[editable]).mean()),
                    'raw_sum_over_cap_fraction': float((abs(total[editable]) > .15).mean()),
                    'tanh_vs_hard_output_absmean': float(abs(images['raw_sum_tanh']-images['raw_sum_hard'])[editable].mean()),
                    'tanh_retained_vs_hard_absolute_sum': float(abs(images['raw_sum_tanh']-base)[editable].sum()/max(abs(images['raw_sum_hard']-base)[editable].sum(), 1e-8))})
                metrics = {}
                for arm, array in images.items():
                    if not np.isfinite(array).all() or not np.array_equal(array[~editable], base[~editable]) or np.max(abs(array-base)-.15*strength) > 1e-6:
                        raise RuntimeError('Protection/cap/finite failed')
                    contour, _ = otsu_contour(array)
                    metrics[arm] = {'boundary_l1': float(abs(array-target)[boundary].mean()),
                        'outer_l1': float(abs(array-target)[outer].mean()), 'asd': compare_contours(contour, ref)['independent_asd_vox'],
                        'support_absdelta': float(abs(build_anatomical_support(array, lesion)[0].astype(bool).mean()-rs.mean()))}
                for arm, values in metrics.items():
                    row = dict(values)
                    for ref_arm in ['B0', 'control07']:
                        row.update({k+'_ratio_vs_'+ref_arm: v/max(metrics[ref_arm][k], 1e-8) for k, v in values.items()})
                    rows[kind][arm].append(row)
            dump(a.out/'CASES_PRIVATE.json', {'sources': reg['sources'][:n], 'metrics': rows, 'details': details})
            print(f'CAP DIAGNOSIS {n}/{len(reg["sources"])}', flush=True)
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_FIXED_CAP_COMPARISON', 'n_fit_sources': len(reg['sources']),
        'optimizer_updates': 0, 'metrics': {kind: {arm: summarize(v) for arm, v in arms.items()} for kind, arms in rows.items()},
        'details': {kind: summarize(v) for kind, v in details.items()}, 'protection_and_cap': 'PASS',
        'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'transport', 'out']: p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); (register if a.mode == 'register' else run)(a)
