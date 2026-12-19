"""Fit-only comparison of displacement predictions under one fixed intensity/cap."""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
from scipy import ndimage
import diagnose_transport_prediction as predictor
from diagnose_transport_cap import raw_sum_output
from diagnose_edge_position import summarize
import repair_transport_trial as architecture
import repair_separated_trial as separated
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_geometry_trial import GeometryAdapter
from repair_sideaware_trial import signed_gate
from repair_decoder_trial import protocol, private_path, torch_read, tail_model
from independent_boundary_metrics import otsu_contour, compare_contours
from server_diagnosis import dump, sha, build_anatomical_support

ARMS = ['B0', 'control07', 'ridge_transport', 'trial10_transport', 'trial11_transport']


def fit_statistics(prediction, label, derivative, strength, mask):
    error = prediction-label
    w = strength**2*(derivative**2+.01**2)
    return {'weighted_square_error': float((w*error**2)[mask].sum()/max(w[mask].sum(), 1e-12)),
            'intensity_weighted_absolute_error': float((strength*abs(derivative)*abs(error))[mask].mean()),
            'prediction_absmean': float(abs(prediction[mask]).mean()),
            'prediction_positive_fraction': float((prediction[mask] > 0).mean()),
            'label_positive_fraction': float((label[mask] > 0).mean())}


def hashes(a):
    paths = {'implementation': Path(__file__), 'trial07': a.trial/'PROTOCOL.json',
        'trial10': a.trial10/'PROTOCOL.json', 'trial11': a.trial11/'PROTOCOL.json',
        'control': a.trial/'B3_boundary_seed20260920/head.pt',
        'head10': a.trial10/'B3_boundary_seed20260920/head.pt',
        'head11': a.trial11/'B3_boundary_seed20260920/head.pt',
        'predictor': Path(predictor.__file__), 'architecture': Path(architecture.__file__),
        'cap': Path(__file__).with_name('diagnose_transport_cap.py'),
        'transport_protocol': a.transport/'PROTOCOL.json', 'transport_weights': a.transport/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt'}
    return {key: sha(path) for key, path in paths.items()}


def register(a):
    private_path(a.out); separated.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.transport/'PROTOCOL.json').read_text())
    if reg['trial_protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or reg['fit_check'] != spec['splits']['fit'][1::2]:
        raise RuntimeError('Transport scope changed')
    for path in [a.trial10, a.trial11]:
        sp = protocol(path)
        if sp['splits'] != spec['splits'] or sp['transport_implementation_sha256'] != sha(Path(architecture.__file__)):
            raise RuntimeError('Trial identity mismatch')
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json', {'status': 'REGISTERED_BEFORE_FIXED_DISPLACEMENT_FIT_COMPARISON',
        'hashes': hashes(a), 'sources': reg['fit_check'], 'arms': ARMS, 'optimizer_updates': 0,
        'generated_variant': 0,
        'composition': 'Same frozen repair07 raw intensity for all three displacement predictions; same raw-sum0.15tanh cap and gate. Transport fields are ridge-clipped, trial10tanh, or trial11tanh. No rescaling/refit.',
        'fit_scores': 'Same original B0 residual displacement labels. Report per-side strength^2*(derivative^2+0.01^2) weighted squared error, and strength*abs(derivative) weighted absolute error normalized per-side voxel count. Source MRI never enters prediction.',
        'limits': 'Adaptive fit-only diagnosis. Ridge saw16 other fit sources; trial10/11 sawall32. Comparison is intentionally not equal-data generalization evidence. Common intensity composition measures transport predictions conditionally, not complete models. No tune/audit or candidate promotion.'})


def load_model(trial, cls, head):
    path = trial/'B3_boundary_seed20260920/head.pt'; ck = torch_read(path)
    if ck['protocol_sha256'] != sha(trial/'PROTOCOL.json') or sha(path) != json.loads((path.parent/'TRAIN_COMPLETE.json').read_text())['head_sha256']:
        raise RuntimeError('Checkpoint changed')
    model = cls(head).eval(); model.delta.load_state_dict(ck['delta_state']); return model


def run(a):
    shared.setup(); private_path(a.out); separated.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes'] != hashes(a) or (a.out/'RESULT.json').exists(): raise RuntimeError('Registration changed or result exists')
    if reg['sources'] != spec['splits']['fit'][1::2] or reg['arms'] != ARMS: raise RuntimeError('Scope changed')
    ae = shared.base_model(a); head = tail_model(ae)
    control = load_model(a.trial, GeometryAdapter, head)
    models = {'trial10_transport': load_model(a.trial10, architecture.TransportAdapter, head),
              'trial11_transport': load_model(a.trial11, architecture.TransportAdapter, head)}
    del ae, head
    tk = torch_read(a.transport/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt')
    if tk['protocol_sha256'] != sha(a.transport/'PROTOCOL.json'): raise RuntimeError('Ridge identity mismatch')
    weights = tk['weights']['linear_transport']; records = generated.cache_records(a)
    rows = {kind: {arm: [] for arm in ARMS} for kind in ['paired', 'generated']}
    scores = {kind: {arm: [] for arm in ARMS[2:]} for kind in rows}
    with torch.no_grad():
        for n, source in enumerate(reg['sources'], 1):
            item = shared.cache_item(spec, source, 'fit'); gate = signed_gate(item)
            gn = gate[0, 0].cpu().numpy(); strength = abs(gn); editable = strength > 0
            target = item['target'][0].numpy(); lesion = item['lesion'][0].numpy().astype(bool)
            envelope = item['envelope'].numpy().astype(bool); boundary = item['boundary'][0].numpy().astype(bool)
            outer = item['outer_band'].numpy().astype(bool)
            ref, _ = otsu_contour(target); rs = build_anatomical_support(target, lesion)[0].astype(bool)
            gen = generated.generated_item(a, spec, source, records)
            for kind, feature in [('paired', item['features']), ('generated', gen['features'][0])]:
                f = feature[None].cuda(); base = torch.tanh(control.base(f))[0, 0].cpu().numpy()
                x = torch.cat([f, gate], 1); raw = control.delta(x)
                intensity = torch.where(gate > 0, raw[:, :1], raw[:, 1:2])[0, 0].cpu().numpy()
                extras, normal, derivative = predictor.geometry_inputs(base, envelope)
                label = predictor.displacement_label(base, target, derivative)
                fields = {'ridge_transport': predictor.predict_displacement(f, gate, extras, weights)}
                for arm, model in models.items():
                    raw = model.delta.transport(x)
                    fields[arm] = torch.where(gate > 0, raw[:, :1], raw[:, 1:2]).tanh()[0, 0].cpu().numpy()
                images = {'B0': base, 'control07': control(f, gate)[0, 0].cpu().numpy()}
                for arm, displacement in fields.items():
                    sampled = ndimage.map_coordinates(base, np.indices(base.shape, dtype=np.float32)+normal*displacement, order=1, mode='nearest', prefilter=False)
                    images[arm] = raw_sum_output(base, intensity, sampled-base, strength, 'tanh')
                    score = {}
                    for side, mask in [('inner', gn > 0), ('outer', gn < 0)]:
                        score.update({side+'_'+k: v for k, v in fit_statistics(displacement, label, derivative, strength, mask).items()})
                    scores[kind][arm].append(score)
                values = {}
                for arm, array in images.items():
                    if not np.isfinite(array).all() or not np.array_equal(array[~editable], base[~editable]) or np.max(abs(array-base)-.15*strength) > 1e-6:
                        raise RuntimeError('Protection/cap/finite failed')
                    contour, _ = otsu_contour(array)
                    values[arm] = {'boundary_l1': float(abs(array-target)[boundary].mean()),
                        'outer_l1': float(abs(array-target)[outer].mean()), 'asd': compare_contours(contour, ref)['independent_asd_vox'],
                        'support_absdelta': float(abs(build_anatomical_support(array, lesion)[0].astype(bool).mean()-rs.mean()))}
                for arm, value in values.items():
                    row = dict(value); row.update({k+'_ratio_vs_B0': v/max(values['B0'][k], 1e-8) for k, v in value.items()})
                    rows[kind][arm].append(row)
            dump(a.out/'CASES_PRIVATE.json', {'sources': reg['sources'][:n], 'metrics': rows, 'fit_scores': scores})
            print(f'DISPLACEMENT FIT {n}/{len(reg["sources"])}', flush=True)
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_FIXED_DISPLACEMENT_PREDICTIONS', 'n_fit_sources': len(reg['sources']),
        'optimizer_updates': 0, 'metrics': {kind: {arm: summarize(v) for arm, v in arms.items()} for kind, arms in rows.items()},
        'fit_scores': {kind: {arm: summarize(v) for arm, v in arms.items()} for kind, arms in scores.items()},
        'protection_and_cap': 'PASS', 'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': reg['limits']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'trial10', 'trial11', 'transport', 'out']: p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); (register if a.mode == 'register' else run)(a)
