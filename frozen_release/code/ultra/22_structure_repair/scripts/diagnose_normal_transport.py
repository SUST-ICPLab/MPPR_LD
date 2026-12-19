"""Fit-only test of spatially varying boundary transport, not a candidate.

The displacement is an oracle from source intensity and the baseline normal
derivative. Unlike a shared shrink/expand shift, its sign varies spatially.
No fitting, grid search, tune access or metric feedback enters its construction.
"""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
from scipy import ndimage
import repair_separated_trial as separated
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_geometry_trial import GeometryAdapter
from repair_sideaware_trial import signed_gate
from repair_decoder_trial import protocol, private_path, torch_read, tail_model
from diagnose_edge_position import normal_field, FIT_INDICES, summarize
from independent_boundary_metrics import otsu_contour, compare_contours
from server_diagnosis import dump, sha, build_anatomical_support


def transport_oracle(base, target, envelope, strength):
    normal = normal_field(envelope)
    grid = np.indices(base.shape, dtype=np.float32)
    def sample(amount):
        return ndimage.map_coordinates(base, grid+amount*normal, order=1, mode='nearest', prefilter=False)
    derivative = sample(.5)-sample(-.5)
    # Tikhonov damp a first-order scalar displacement solve. Fixed values are
    # in normalized image units (0.01) and working-grid voxels (1.0).
    displacement = np.clip((target-base)*derivative/(derivative**2+.01**2), -1., 1.)
    warped = sample(displacement)
    result = np.where(strength > 0, np.clip(base+strength*np.clip(warped-base, -.15, .15), -1, 1), base)
    return result.astype(np.float32), displacement, derivative


def residual_regions(envelope, editable):
    distance = ndimage.distance_transform_edt(envelope)-ndimage.distance_transform_edt(~envelope)
    normal = normal_field(envelope)
    curvature = sum(np.gradient(normal[axis], axis=axis) for axis in range(3))
    return {'inner': editable & envelope, 'outer': editable & ~envelope,
        'distance_le_1': editable & (abs(distance) <= 1.01),
        'distance_gt_1': editable & (abs(distance) > 1.01),
        'curvature_le_025': editable & (abs(curvature) <= .25),
        'curvature_gt_025': editable & (abs(curvature) > .25)}


def register(a):
    private_path(a.out); a.out.mkdir(exist_ok=False); separated.install(a.trial); spec = protocol(a.trial)
    dump(a.out/'PROTOCOL.json', {'status': 'REGISTERED_BEFORE_SPATIALLY_VARYING_NORMAL_TRANSPORT_DIAGNOSIS',
        'implementation_sha256': sha(Path(__file__)), 'normal_helper_sha256': sha(Path(__file__).with_name('diagnose_edge_position.py')),
        'trial_protocol_sha256': sha(a.trial/'PROTOCOL.json'),
        'sources': [spec['splits']['fit'][i] for i in FIT_INDICES], 'generated_variant': 0,
        'optimizer_updates': 0, 'models': ['B0', 'repair07', 'normal_transport_oracle', 'intensity_oracle'],
        'transport': 'Source-residual times baseline normal derivative divided by derivative squared plus 0.01 squared; displacement clipped +/-1 voxel. Derivative central half-voxel samples. Interpolate original baseline along source-support normal, then apply original strength and 0.15 total cap.',
        'regions': 'inner/outer; source-support absolute distance <=1.01/>1.01; absolute normal divergence <=0.25/>0.25. All restricted to existing nonzero gate.',
        'selection': 'One fixed diagnostic, no displacement/damping search, no tune/audit access, no candidate selection.',
        'limits': 'Both oracle arms use real source intensities at each voxel and cannot be deployed. A geometric oracle may explain errors but cannot establish learnable displacement, preserved diversity or independent anatomy.'})


def run(a):
    shared.setup(); private_path(a.out); separated.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['implementation_sha256'] != sha(Path(__file__)) or reg['trial_protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or reg['normal_helper_sha256'] != sha(Path(__file__).with_name('diagnose_edge_position.py')):
        raise RuntimeError('Registration changed')
    if (a.out/'RESULT.json').exists(): raise RuntimeError('Refusing overwrite')
    sources = [spec['splits']['fit'][i] for i in FIT_INDICES]
    if sources != reg['sources']: raise RuntimeError('Scope mismatch')
    ae = shared.base_model(a); model = GeometryAdapter(tail_model(ae)); del ae
    path = a.trial/'B3_boundary_seed20260920/head.pt'; ck = torch_read(path)
    if ck['protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or sha(path) != json.loads((path.parent/'TRAIN_COMPLETE.json').read_text())['head_sha256']:
        raise RuntimeError('Checkpoint changed')
    model.delta.load_state_dict(ck['delta_state']); records = generated.cache_records(a)
    rows = {kind: {arm: [] for arm in reg['models']} for kind in ['paired', 'generated']}
    locations = {kind: [] for kind in rows}
    with torch.no_grad():
        for n, source in enumerate(sources, 1):
            item = shared.cache_item(spec, source, 'fit'); gate = signed_gate(item)
            strength = gate[0, 0].abs().cpu().numpy(); editable = strength > 0
            envelope = item['envelope'].numpy().astype(bool); target = item['target'][0].numpy()
            lesion = item['lesion'][0].numpy().astype(bool); masks = residual_regions(envelope, editable)
            ref, _ = otsu_contour(target); rs = build_anatomical_support(target, lesion)[0].astype(bool)
            gi = generated.generated_item(a, spec, source, records)
            for kind, feature in [('paired', item['features']), ('generated', gi['features'][0])]:
                f = feature[None].cuda(); base = torch.tanh(model.base(f))[0, 0].cpu().numpy()
                pred = model(f, gate)[0, 0].cpu().numpy()
                transported, displacement, derivative = transport_oracle(base, target, envelope, strength)
                oracle = np.where(editable, base+np.clip(target-base, -.15*strength, .15*strength), base)
                images = {'B0': base, 'repair07': pred, 'normal_transport_oracle': transported, 'intensity_oracle': oracle}
                bvalues = None
                for arm, array in images.items():
                    if not np.array_equal(array[~editable], base[~editable]) or np.max(abs(array-base)-.15*strength) > 1e-6:
                        raise RuntimeError('Protection/cap failed')
                    contour, _ = otsu_contour(array)
                    values = {'boundary_l1': float(abs(array-target)[item['boundary'][0].numpy().astype(bool)].mean()),
                        'outer_l1': float(abs(array-target)[item['outer_band'].numpy().astype(bool)].mean()),
                        'asd': compare_contours(contour, ref)['independent_asd_vox'],
                        'support_absdelta': float(abs(build_anatomical_support(array, lesion)[0].astype(bool).mean()-rs.mean()))}
                    if arm == 'B0': bvalues = values.copy()
                    values.update({k+'_ratio_vs_B0': v/max(bvalues[k], 1e-8) for k,v in values.copy().items()})
                    rows[kind][arm].append(values)
                loc = {}
                for label, mask in masks.items():
                    if not mask.any(): raise RuntimeError('Empty preregistered region')
                    loc[label+'_editable_fraction'] = float(mask.sum()/editable.sum())
                    loc[label+'_B0_l1'] = float(abs(base-target)[mask].mean())
                    loc[label+'_repair07_l1'] = float(abs(pred-target)[mask].mean())
                    loc[label+'_remaining_signed_error'] = float((pred-target)[mask].mean())
                    loc[label+'_baseline_normal_derivative_absmean'] = float(abs(derivative)[mask].mean())
                    loc[label+'_oracle_positive_displacement_fraction'] = float((displacement[mask] > 0).mean())
                locations[kind].append(loc)
            dump(a.out/'CASES_PRIVATE.json', {'sources': sources[:n], 'metrics': rows, 'locations': locations})
            print(f'NORMAL TRANSPORT {n}/8', flush=True)
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_NORMAL_TRANSPORT_ORACLE_DIAGNOSTIC', 'n_fit_sources':len(sources),
        'optimizer_updates':0, 'metrics': {kind:{arm:summarize(v) for arm,v in arms.items()} for kind,arms in rows.items()},
        'residual_locations': {kind:summarize(v) for kind,v in locations.items()},
        'protocol_sha256':sha(a.out/'PROTOCOL.json'), 'limits':reg['limits']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'out']: p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); (register if a.mode == 'register' else run)(a)
