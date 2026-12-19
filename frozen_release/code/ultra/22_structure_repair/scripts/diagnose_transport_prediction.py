"""Matched fit-only prediction of oracle transport from inference-time inputs.

Analytic displacement labels depend on source intensity during fitting only.
Two fixed ridge models see identical samples; held-out fit images never supply
target intensities to the prediction path. No tune/audit or candidate promotion.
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
from diagnose_linear_capacity import design_rows, solve_system, SAMPLE_PER_SIDE, RIDGE
from diagnose_edge_position import normal_field, summarize
from independent_boundary_metrics import otsu_contour, compare_contours
from server_diagnosis import dump, sha, build_anatomical_support

EXTRA_DIM = 7


def geometry_inputs(base, envelope):
    normal = normal_field(envelope); grid = np.indices(base.shape, dtype=np.float32)
    plus = ndimage.map_coordinates(base, grid+.5*normal, order=1, mode='nearest', prefilter=False)
    minus = ndimage.map_coordinates(base, grid-.5*normal, order=1, mode='nearest', prefilter=False)
    derivative = plus-minus
    distance = ndimage.distance_transform_edt(envelope)-ndimage.distance_transform_edt(~envelope)
    curvature = sum(np.gradient(normal[axis], axis=axis) for axis in range(3))
    extra = np.concatenate([normal, np.clip(distance/3, -1, 1)[None], curvature[None], derivative[None], base[None]])
    return extra.astype(np.float32), normal, derivative


def augment(x, extras):
    return np.concatenate([x[:, :-1], extras.astype(np.float64), x[:, -1:]], axis=1)


def displacement_label(base, target, derivative):
    return np.clip((target-base)*derivative/(derivative**2+.01**2), -1, 1)


def predict_displacement(feature, gate, extras, weights):
    device = feature.device
    kernel = torch.as_tensor(weights[:, :675].reshape(2, 25, 3, 3, 3), dtype=feature.dtype, device=device)
    bias = torch.as_tensor(weights[:, -1], dtype=feature.dtype, device=device)
    raw = torch.nn.functional.conv3d(torch.cat([feature, gate], 1), kernel, bias, padding=1)
    if weights.shape[1] == 676+EXTRA_DIM:
        tensor = torch.as_tensor(extras[None], device=device, dtype=feature.dtype)
        extra = torch.as_tensor(weights[:, 675:-1, None, None, None], device=device, dtype=feature.dtype)
        raw = raw+torch.nn.functional.conv3d(tensor, extra)
    elif weights.shape[1] != 676: raise RuntimeError('Unknown design')
    return torch.where(gate > 0, raw[:, :1], raw[:, 1:2]).clamp(-1, 1)[0, 0].cpu().numpy()


def warp_prediction(base, normal, displacement, strength):
    coords = np.indices(base.shape, dtype=np.float32)+normal*displacement
    warped = ndimage.map_coordinates(base, coords, order=1, mode='nearest', prefilter=False)
    return np.where(strength > 0, np.clip(base+strength*np.clip(warped-base, -.15, .15), -1, 1), base).astype(np.float32)


def register(a):
    private_path(a.out); a.out.mkdir(exist_ok=False); separated.install(a.trial); spec = protocol(a.trial)
    dump(a.out/'PROTOCOL.json', {'status':'REGISTERED_BEFORE_MATCHED_TRANSPORT_PREDICTION',
        'implementation_sha256':sha(Path(__file__)), 'linear_helper_sha256':sha(Path(__file__).with_name('diagnose_linear_capacity.py')),
        'normal_helper_sha256':sha(Path(__file__).with_name('diagnose_edge_position.py')),
        'trial_protocol_sha256':sha(a.trial/'PROTOCOL.json'), 'fit_solve':spec['splits']['fit'][::2], 'fit_check':spec['splits']['fit'][1::2],
        'seed':20260921, 'ridge':RIDGE, 'sample_per_side_per_branch_per_source':SAMPLE_PER_SIDE,
        'models':['B0','repair07','linear_transport','geometry_transport'],
        'designs':{'linear_transport':676, 'geometry_transport':676+EXTRA_DIM},
        'extras':'Centre support normal3, clipped signed distance/3, normal divergence, baseline normal derivative and decoded intensity; seven deterministic inference-time inputs.',
        'target':'Source residual times baseline normal derivative / (derivative squared + 0.01 squared), clipped +/-1 voxel.',
        'weight':'gate strength squared times (baseline normal derivative squared + 0.01 squared); same weights/samples for both arms.',
        'inference':'Predicted displacement clipped +/-1, trilinear baseline sample along support normal, unchanged permission and total intensity cap 0.15*strength.',
        'selection':'Fixed two-design diagnostic, no hyperparameter search; all sixteen odd-position fit sources, paired and generated variant0.',
        'optimizer_updates':0,
        'limits':'Diagnostic oracle labels in fitting, no clinical/anatomical proof. No source intensity in held-out prediction; labels for scoring only. Unseen by this fit only, all are historical model training sources. No tune/audit, diversity or candidate acceptance.'})


def run(a):
    shared.setup(); private_path(a.out); separated.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    for path,key in [(Path(__file__),'implementation_sha256'), (Path(__file__).with_name('diagnose_linear_capacity.py'),'linear_helper_sha256'), (Path(__file__).with_name('diagnose_edge_position.py'),'normal_helper_sha256'), (a.trial/'PROTOCOL.json','trial_protocol_sha256')]:
        if sha(path) != reg[key]: raise RuntimeError('Registration changed')
    if (a.out/'RESULT.json').exists(): raise RuntimeError('Refusing overwrite')
    if reg['fit_solve'] != spec['splits']['fit'][::2] or reg['fit_check'] != spec['splits']['fit'][1::2]: raise RuntimeError('Scope changed')
    ae = shared.base_model(a); model = GeometryAdapter(tail_model(ae)); del ae
    path = a.trial/'B3_boundary_seed20260920/head.pt'; ck = torch_read(path)
    if ck['protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or sha(path) != json.loads((path.parent/'TRAIN_COMPLETE.json').read_text())['head_sha256']:
        raise RuntimeError('Checkpoint changed')
    model.delta.load_state_dict(ck['delta_state']); records = generated.cache_records(a); rng = np.random.default_rng(reg['seed'])
    grams = {arm:[np.zeros((dim,dim),np.float64) for _ in range(2)] for arm,dim in reg['designs'].items()}
    crosses = {arm:[np.zeros(dim,np.float64) for _ in range(2)] for arm,dim in reg['designs'].items()}
    sums = [0.,0.]; counts = [0,0]
    with torch.no_grad():
        for n,source in enumerate(reg['fit_solve'],1):
            item = shared.cache_item(spec,source,'fit'); gate = signed_gate(item); gn = gate[0,0].cpu().numpy()
            target = item['target'][0].numpy(); envelope = item['envelope'].numpy().astype(bool)
            gen = generated.generated_item(a,spec,source,records)
            for feature in [item['features'],gen['features'][0]]:
                base = torch.tanh(model.base(feature[None].cuda()))[0,0].cpu().numpy()
                extras,normal,derivative = geometry_inputs(base,envelope); label = displacement_label(base,target,derivative)
                for side in (0,1):
                    coords = np.argwhere(gn > 0 if side == 0 else gn < 0); size = min(len(coords),SAMPLE_PER_SIDE)
                    coords = coords[rng.choice(len(coords),size,replace=False)]; ix = tuple(coords.T)
                    x = design_rows(feature.numpy(),gn,coords)
                    designs = {'linear_transport':x, 'geometry_transport':augment(x,extras[:,ix[0],ix[1],ix[2]].T)}
                    strength = abs(gn[ix]).astype(np.float64)*np.sqrt(derivative[ix].astype(np.float64)**2+.01**2)
                    y = label[ix].astype(np.float64)*strength
                    for arm,design in designs.items():
                        design = design*strength[:,None]; grams[arm][side] += design.T@design; crosses[arm][side] += design.T@y
                    sums[side] += float((strength**2).sum()); counts[side] += size
            print(f'TRANSPORT SOLVE {n}/16',flush=True)
    weights = {}; residuals = {}
    for arm in grams:
        solved = [solve_system(grams[arm][side],crosses[arm][side],sums[side]) for side in (0,1)]
        weights[arm] = np.stack([v[0] for v in solved]); residuals[arm] = [v[1] for v in solved]
    torch.save({'status':'FIT_DIAGNOSTIC_NOT_CANDIDATE','weights':weights,'protocol_sha256':sha(a.out/'PROTOCOL.json')},a.out/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt')
    rows = {kind:{arm:[] for arm in reg['models']} for kind in ['paired','generated']}
    with torch.no_grad():
        for n,source in enumerate(reg['fit_check'],1):
            item = shared.cache_item(spec,source,'fit'); gate = signed_gate(item); gn = gate[0,0].cpu().numpy(); strength = abs(gn)
            envelope = item['envelope'].numpy().astype(bool); target = item['target'][0].numpy(); lesion = item['lesion'][0].numpy().astype(bool)
            gen = generated.generated_item(a,spec,source,records)
            ref,_ = otsu_contour(target); rs = build_anatomical_support(target,lesion)[0].astype(bool)
            for kind,feature in [('paired',item['features']),('generated',gen['features'][0])]:
                f = feature[None].cuda(); base = torch.tanh(model.base(f))[0,0].cpu().numpy()
                extras,normal,_ = geometry_inputs(base,envelope)
                # No target or target-derived field enters either prediction.
                images = {'B0':base,'repair07':model(f,gate)[0,0].cpu().numpy()}
                images.update({arm:warp_prediction(base,normal,predict_displacement(f,gate,extras,w),strength) for arm,w in weights.items()})
                bvalues = None
                for arm,array in images.items():
                    if not np.array_equal(array[strength == 0],base[strength == 0]) or np.max(abs(array-base)-.15*strength) > 1e-6:
                        raise RuntimeError('Protection/cap failed')
                    contour,_ = otsu_contour(array)
                    values = {'boundary_l1':float(abs(array-target)[item['boundary'][0].numpy().astype(bool)].mean()),
                        'outer_l1':float(abs(array-target)[item['outer_band'].numpy().astype(bool)].mean()),
                        'asd':compare_contours(contour,ref)['independent_asd_vox'],
                        'support_absdelta':float(abs(build_anatomical_support(array,lesion)[0].astype(bool).mean()-rs.mean()))}
                    if arm == 'B0': bvalues = values.copy()
                    values.update({k+'_ratio_vs_B0':v/max(bvalues[k],1e-8) for k,v in values.copy().items()}); rows[kind][arm].append(values)
            dump(a.out/'CASES_PRIVATE.json',{'sources':reg['fit_check'][:n],'metrics':rows})
            print(f'TRANSPORT CHECK {n}/16',flush=True)
    dump(a.out/'RESULT.json',{'status':'FIT_ONLY_MATCHED_TRANSPORT_PREDICTION','n_fit_solve':16,'n_fit_check':16,'optimizer_updates':0,
        'samples_per_side':counts,'solve_relative_residuals':residuals,
        'metrics':{kind:{arm:summarize(v) for arm,v in arms.items()} for kind,arms in rows.items()},
        'protocol_sha256':sha(a.out/'PROTOCOL.json'),'limits':reg['limits']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode',choices=['register','evaluate'])
    for name in ['asset-root','trial','out']:p.add_argument('--'+name,type=Path,required=True)
    a = p.parse_args(); (register if a.mode == 'register' else run)(a)
