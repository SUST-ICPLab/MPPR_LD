"""Fit-only normal-displacement and threshold-drift diagnosis, not a candidate.

Native evaluation stays unchanged. Frozen-threshold results only decompose the
measurement. A shared displacement is selected using paired fit intensities;
generated fit images only assess transfer. No tune/audit images are accessed.
"""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
from scipy import ndimage
from server_diagnosis import dump, sha, upsample_blocks, build_anatomical_support
from repair_decoder_trial import protocol, private_path, torch_read, tail_model
from repair_gated_trial import setup, base_model, cache_item
from repair_sideaware_trial import signed_gate
from repair_geometry_trial import GeometryAdapter
from independent_boundary_metrics import otsu_contour, compare_contours

SHIFTS = [-1., -.5, -.25, 0., .25, .5, 1.]
FIT_INDICES = [0, 4, 8, 12, 16, 20, 24, 28]


def normal_field(envelope):
    e = np.asarray(envelope, bool)
    distance = ndimage.distance_transform_edt(e)-ndimage.distance_transform_edt(~e)
    normal = np.stack(np.gradient(distance)).astype(np.float32)
    normal /= np.maximum(np.sqrt((normal**2).sum(0)), 1e-6)
    return normal


def normal_shift(base, normal, strength, shift):
    """Positive sampling displacement goes inward, tending to expand foreground."""
    if shift == 0:
        return base.copy()
    grid = np.indices(base.shape, dtype=np.float32)
    sampled = ndimage.map_coordinates(base, grid+float(shift)*normal,
                                     order=1, mode='nearest', prefilter=False)
    delta = strength*np.clip(sampled-base, -.15, .15)
    result = np.clip(base+delta, -1., 1.)
    return np.where(strength > 0, result, base).astype(np.float32)


def contour_at(array, threshold):
    smooth = ndimage.gaussian_filter(np.asarray(array, np.float32), .6)
    labels, _ = ndimage.label(smooth > threshold, structure=np.ones((3, 3, 3)))
    counts = np.bincount(labels.ravel()); counts[0] = 0
    if not counts.max():
        raise RuntimeError('Empty diagnostic contour')
    return ndimage.binary_fill_holes(labels == int(counts.argmax()))


def summarize(rows):
    return {key: {'median': float(np.median([row[key] for row in rows])),
                  'min': float(min(row[key] for row in rows)),
                  'max': float(max(row[key] for row in rows))} for key in rows[0]}


def register(a):
    private_path(a.out); a.out.mkdir(exist_ok=False)
    spec = protocol(a.trial)
    dump(a.out/'PROTOCOL.json', {
        'status': 'FIT_ONLY_DIAGNOSTIC_REGISTERED_BEFORE_COMPUTATION',
        'trial_protocol_sha256': sha(a.trial/'PROTOCOL.json'),
        'implementation_sha256': sha(Path(__file__)),
        'fit_indices': FIT_INDICES, 'shifts_working_voxels': SHIFTS,
        'sources': [spec['splits']['fit'][i] for i in FIT_INDICES],
        'selection': 'Choose one shared shift with smallest mean paired boundary L1 across eight fit sources; ties prefer smallest absolute shift.',
        'scope': 'Same fixed eight fit sources, one conditioned generated variant. No tune/audit reads. No candidate promotion.',
        'limits': 'Uniform normal displacement is only one restricted mechanism. Reference MRI is used to score fit images. Automatic contours are not anatomy labels. Frozen thresholds decompose measurement and cannot replace native acceptance.'})


def run(a):
    setup(); private_path(a.out)
    if (a.out/'RESULT.json').exists(): raise RuntimeError('Refusing overwrite')
    registration = json.loads((a.out/'PROTOCOL.json').read_text())
    if registration['implementation_sha256'] != sha(Path(__file__)) or registration['trial_protocol_sha256'] != sha(a.trial/'PROTOCOL.json'):
        raise RuntimeError('Diagnostic registration changed')
    spec = protocol(a.trial)
    if sha(Path(__file__).with_name('repair_geometry_trial.py')) != spec['geometry_implementation_sha256']:
        raise RuntimeError('Geometry implementation changed')
    sources = [spec['splits']['fit'][i] for i in FIT_INDICES]
    if sources != registration['sources']: raise RuntimeError('Fit scope mismatch')
    ae = base_model(a); model = GeometryAdapter(tail_model(ae)).eval()
    checkpoint = a.trial/'B3_boundary_seed20260920/head.pt'
    ck = torch_read(checkpoint)
    done = json.loads((checkpoint.parent/'TRAIN_COMPLETE.json').read_text())
    if ck['protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or done['head_sha256'] != sha(checkpoint):
        raise RuntimeError('Checkpoint identity mismatch')
    model.delta.load_state_dict(ck['delta_state'])
    base = a.asset_root/'code/ultra'
    gp = base/'20_generation_parameter_evaluation/outputs/step20_new_synthetic_v1/new_synthetic_latents.pt'
    complete = json.loads((a.trial/'evaluation_tune_seed20260920/COMPLETE.json').read_text())
    if sha(gp) != complete['generated_payload_sha256']: raise RuntimeError('Generated asset mismatch')
    generated = torch_read(gp)
    if generated['test_used'] is not False or any(m['split'] != 'train' for m in generated['metadata']):
        raise RuntimeError('Generated scope violation')
    lookup = {str(m['subject_id']): i for i, m in enumerate(generated['metadata'])}
    lp = base/'16c_multiscale_latent_diffusion/dataset/step16c_multiscale_latents.pt'
    if sha(lp) != spec['hashes']['latent']: raise RuntimeError('Latent identity mismatch')
    payload = torch_read(lp)
    mean = torch.as_tensor(payload['normalization']['parent']['channel_mean'], device='cuda').view(1, 2, 1, 1, 1)
    std = torch.as_tensor(payload['normalization']['parent']['channel_std'], device='cuda').view(1, 2, 1, 1, 1)
    del payload
    rows = []; shifts = {str(s): [] for s in SHIFTS}
    with torch.no_grad():
        for n, source in enumerate(sources, 1):
            item = cache_item(spec, source, 'fit'); gate = signed_gate(item)
            strength = gate[0, 0].abs().cpu().numpy(); protected = strength == 0
            normal = normal_field(item['envelope'].numpy())
            target = item['target'][0].numpy(); lesion = item['lesion'][0].numpy().astype(bool)
            boundary = item['boundary'][0].numpy().astype(bool)
            ref, ref_threshold = otsu_contour(target)
            ref_support = build_anatomical_support(target, lesion)[0].astype(bool)
            feature = item['features'][None].cuda(); i = lookup[source]
            latent = (upsample_blocks(generated['lesion_generated_low'][i, 0:1])+generated['lesion_generated_residual'][i, 0:1]).cuda()*std+mean
            gf = ae.decoder[:-2](ae.conv_decode(latent))
            inputs = {'paired': feature, 'generated': gf}; row = {}; case_shifts = {str(s): {} for s in SHIFTS}
            for kind, f in inputs.items():
                b = torch.tanh(ae.decoder[-2](f))[0, 0].cpu().numpy()
                c = model(f, gate)[0, 0].cpu().numpy()
                if not np.array_equal(c[protected], b[protected]): raise RuntimeError('Protection failed')
                bm, bt = otsu_contour(b); cm, ct = otsu_contour(c)
                ba = compare_contours(bm, ref)['independent_asd_vox']
                ca = compare_contours(cm, ref)['independent_asd_vox']
                frozen = contour_at(c, bt)
                bs, bst = build_anatomical_support(b, lesion)
                cs, cst = build_anatomical_support(c, lesion)
                fixed_support = ((np.abs(c) > bst['nonzero_tolerance']) & (c > bst['background_level']+bst['threshold_margin'])) | lesion
                row.update({kind+'_baseline_asd': ba, kind+'_candidate_asd_ratio': ca/max(ba, 1e-8),
                    kind+'_candidate_frozen_B0_threshold_asd_ratio': compare_contours(frozen, ref)['independent_asd_vox']/max(ba, 1e-8),
                    kind+'_otsu_threshold_change': ct-bt, kind+'_B0_threshold_vs_reference': bt-ref_threshold,
                    kind+'_support_threshold_change': cst['background_level']+cst['threshold_margin']-bst['background_level']-bst['threshold_margin'],
                    kind+'_support_baseline_delta': float(bs.astype(bool).mean()-ref_support.mean()),
                    kind+'_support_candidate_delta': float(cs.astype(bool).mean()-ref_support.mean()),
                    kind+'_support_frozen_B0_threshold_delta': float(fixed_support.mean()-ref_support.mean()),
                    kind+'_candidate_boundary_l1_ratio': float(np.abs(c-target)[boundary].mean()/max(np.abs(b-target)[boundary].mean(), 1e-8))})
                for shift in SHIFTS:
                    shifted = normal_shift(b, normal, strength, shift)
                    if not np.array_equal(shifted[protected], b[protected]) or np.max(np.abs(shifted-b)-.15*strength) > 1e-6:
                        raise RuntimeError('Warp protection/cap failed')
                    sm, _ = otsu_contour(shifted)
                    case_shifts[str(shift)].update({kind+'_boundary_l1': float(np.abs(shifted-target)[boundary].mean()),
                        kind+'_boundary_l1_ratio': float(np.abs(shifted-target)[boundary].mean()/max(np.abs(b-target)[boundary].mean(), 1e-8)),
                        kind+'_asd_ratio': compare_contours(sm, ref)['independent_asd_vox']/max(ba, 1e-8)})
            rows.append(row)
            for shift in SHIFTS: shifts[str(shift)].append(case_shifts[str(shift)])
            dump(a.out/'CASES_PRIVATE.json', {'sources': sources[:n], 'measurements': rows, 'shifts': shifts})
            print(f'EDGE POSITION {n}/{len(sources)}', flush=True)
    chosen = min(SHIFTS, key=lambda s: (np.mean([r['paired_boundary_l1'] for r in shifts[str(s)]]), abs(s)))
    dump(a.out/'RESULT.json', {'status': 'FIT_ONLY_DIAGNOSTIC_NOT_CANDIDATE', 'n_fit_sources': len(sources),
        'generated_variants_per_source': 1, 'metrics': summarize(rows),
        'normal_shift_summaries': {s: summarize(r) for s, r in shifts.items()},
        'paired_fit_selected_shared_shift': chosen, 'selected_shift_metrics': summarize(shifts[str(chosen)]),
        'protocol_sha256': sha(a.out/'PROTOCOL.json'), 'limits': registration['limits']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root', 'trial', 'out']: parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    (register if args.mode == 'register' else run)(args)
