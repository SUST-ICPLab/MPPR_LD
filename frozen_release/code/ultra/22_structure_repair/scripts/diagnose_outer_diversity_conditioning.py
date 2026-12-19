"""Fixed two-seed gradient study: outer coordinates and sample-difference loss.

No optimizer steps, coefficient fitting, line search or tune/audit image access.
All candidate directions are normalized in one fixed input-moment metric.
"""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
import repair_conditioned_residual_trial as architecture
import repair_generated_trial as generated
import repair_gated_trial as shared
from diagnose_branch_conditioning import feature_transform
from diagnose_linear_capacity import design_rows, SAMPLE_PER_SIDE, RIDGE
from diagnose_edge_position import summarize
from repair_decoder_trial import protocol, private_path, torch_read, tail_model, full_loss, roi_mean
from server_diagnosis import dump, sha

BLOCKS = ('inner_intensity', 'outer_intensity', 'outer_transport', 'paired_transport', 'generated_transport')
DIRECTIONS = ('current_coordinates', 'outer_conditioned', 'outer_conditioned_diversity')


def core_parameters(model):
    modules = [model.delta.intensity, model.delta.outer_transport,
               model.delta.inner_transport['paired'], model.delta.inner_transport['generated']]
    return tuple(p for module in modules for p in module.parameters())


def pack_gradients(tensors, parameters):
    values = [np.zeros(tuple(p.shape), np.float64) if g is None else g.detach().cpu().double().numpy()
              for g, p in zip(tensors, parameters)]
    if len(values) != 8 or len(tensors) != len(parameters):
        raise ValueError('Expected native core weight/bias pairs')
    blocks = [np.r_[values[0][i].ravel(), values[1][i:i+1]] for i in [0, 1]]
    blocks += [np.r_[values[i].ravel(), values[i+1].ravel()] for i in [2, 4, 6]]
    result = np.stack(blocks)
    if not np.isfinite(result).all():
        raise RuntimeError('Nonfinite gradient')
    return result


def diversity_loss(first, second, baseline_first, baseline_second, gate):
    # Preserve signed differences, penalizing both suppression and amplification.
    reference = (baseline_first-baseline_second).detach()
    return roi_mean(abs((first-second)-reference), (gate != 0).to(first.dtype))


def normalized_direction(gradient, transforms, moments):
    raw = np.stack([-b@(b.T@g) for b, g in zip(transforms, gradient)])
    squared = sum(float(v@m@v) for v, m in zip(raw, moments))/len(BLOCKS)
    if not np.isfinite(squared) or squared <= 1e-24:
        raise ValueError('Degenerate raw-prediction direction')
    return raw/np.sqrt(squared), float(np.sqrt(squared))


def dependencies(a):
    paths = {'trial': a.trial/'PROTOCOL.json', 'diagnostic_protocol': a.diagnostic/'PROTOCOL.json',
             'diagnostic_result': a.diagnostic/'RESULT.json', 'diagnostic_cases': a.diagnostic/'CASES_PRIVATE.json', 'independent_audit': a.independent,
             'input_transforms': a.trial/'INPUT_TRANSFORMS_PRIVATE.pt'}
    for seed in [20260920, 20260921]:
        paths[str(seed)+'_head'] = a.trial/f'B3_boundary_seed{seed}/head.pt'
        paths[str(seed)+'_training'] = a.trial/f'B3_boundary_seed{seed}/TRAIN_COMPLETE.json'
    for name in [Path(__file__).name, 'repair_conditioned_residual_trial.py', 'repair_paired_intensity_trial.py',
                 'paired_intensity_isolation.py', 'repair_branch_transport_trial.py', 'repair_generated_trial.py',
                 'diagnose_branch_conditioning.py', 'diagnose_linear_capacity.py', 'repair_decoder_trial.py']:
        paths[name] = Path(__file__).with_name(name)
    return {key: sha(p) for key, p in paths.items()}


def register(a):
    private_path(a.out); architecture.install(a.trial); spec = protocol(a.trial)
    previous = json.loads((a.diagnostic/'RESULT.json').read_text())
    audit = json.loads(a.independent.read_text())
    if (previous['status'] != 'FIT_ONLY_FIXED_TWO_SEED_COMPONENT_DIAGNOSIS'
            or audit['status'] != 'PASS_INDEPENDENT_SCALAR_RECOMPUTATION'
            or audit['result_sha256'] != sha(a.diagnostic/'RESULT.json')
            or previous['protocol_sha256'] != sha(a.diagnostic/'PROTOCOL.json')
            or previous['n_sources'] != 16 or previous['cases_sha256'] != sha(a.diagnostic/'CASES_PRIVATE.json') or not audit['closed_audit_unopened']
            or list(a.trial.glob('evaluation_audit_seed*')) or (a.trial/'CLOSED_AUDIT_PROTOCOL.json').exists()):
        raise RuntimeError('Completed fixed component study and unopened audit required')
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json', {
        'status': 'REGISTERED_BEFORE_OUTER_COORDINATES_DIVERSITY_GRADIENT_STUDY',
        'hashes': dependencies(a), 'fit_solve': spec['splits']['fit'][::2], 'fit_check': spec['splits']['fit'][1::2],
        'training_seeds': [20260920, 20260921], 'sampling_seed': 20260922,
        'generated_variants': [0, 1], 'sample_per_side_per_input': SAMPLE_PER_SIDE, 'ridge': RIDGE,
        'optimizer_updates': 0, 'coefficient_fits': 0, 'direction_steps': 0,
        'moments': 'Input25channel3cubed+intercept, gate-squared weights. Paired weight1, each generated variant weight0.5. Outer matrix from pooled outer inputs only; existing paired/generated inner-transport matrices retained. No target MRI, output error or evaluation contour enters moments.',
        'blocks': BLOCKS,
        'core_objective': 'Original17 core-only paired AE+boundary and paired displacement, plus mean over both generated variants of original background+structure+displacement. Paired residual fixed and excluded from this core objective as in17.',
        'diversity_objective': 'Mean absolute discrepancy of signed generated-variant differences versus frozen B0 on editable band. Unit weight1, no margin or weight search; target from same frozen model/input latents, never real MRI.',
        'directions': 'Negative mean core gradient under current block coordinates; same gradient with additional outer intensity/transport input matrix; same new coordinates with core+unit diversity gradient. B B^T only, not AdamW replay. All normalized to identical mean raw block-prediction RMS over five unregularized input moments.',
        'check_metrics': 'Directional derivatives of core components, actual summed paired boundary/global/photo, generated whole-volume diversity, and discrepancy loss. Average gradients on16fit-solve per seed; derivatives on original16fit-check per seed; no update or line search.',
        'reproduction': 'Actual paired boundary/global and generated whole diversity reproduce prior16fit-check scores within2e-7, accounting for CPU NumPy versus GPU reduction order. Runtime protected outputs remain exact and cumulative cap tolerance remains1e-6.',
        'decision': 'Outer conditioning requires held-out-fit core/paired/background descent evidence for both seeds; added difference preservation must improve the discrepancy direction while retaining error-descent evidence. No candidate launched merely because training mean descent is negative.',
        'limits': 'Both frozen models previously saw all32fit; exploratory mechanism study. No final image quality/clinical claim, null-condition test, AdamW trajectory claim, checkpoint selection, tune/audit images, or deployment.'})


def load_model(a, head, seed):
    path = a.trial/f'B3_boundary_seed{seed}/head.pt'
    ck = torch_read(path)
    if (ck['protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or ck['seed'] != seed
            or sha(path) != json.loads((path.parent/'TRAIN_COMPLETE.json').read_text())['head_sha256']):
        raise RuntimeError('Checkpoint identity changed')
    model = architecture.PairedIntensityAdapter(head).eval()
    model.delta.load_state_dict(ck['delta_state'])
    return model


def input_moments(a, spec, reg, cache):
    sums = {key: np.zeros((676, 676), np.float64) for key in ['paired_inner', 'generated_inner', 'outer']}
    masses = {key: 0. for key in sums}; counts = {key: 0 for key in sums}
    rng = np.random.default_rng(reg['sampling_seed'])
    for n, source in enumerate(reg['fit_solve'], 1):
        item = shared.cache_item(spec, source, 'fit'); gate = architecture.transport.transport_gate(item)
        gn = gate[0, 0].cpu().numpy(); gen = generated.generated_item(a, spec, source, cache)
        for purpose, feature, factor in [('paired', item['features'], 1.),
                ('generated', gen['features'][0], .5), ('generated', gen['features'][1], .5)]:
            for side, mask in [('inner', gn > 0), ('outer', gn < 0)]:
                coords = np.argwhere(mask)
                chosen = coords[rng.choice(len(coords), min(len(coords), SAMPLE_PER_SIDE), replace=False)]
                design = design_rows(feature.numpy(), gn, chosen)
                strength = abs(gn[tuple(chosen.T)]).astype(np.float64)*np.sqrt(factor)
                weighted = design*strength[:, None]
                key = purpose+'_inner' if side == 'inner' else 'outer'
                sums[key] += weighted.T@weighted; masses[key] += float(strength@strength); counts[key] += len(chosen)
        print(f'OUTER DIVERSITY MOMENTS {n}/16', flush=True)
    outer, outer_moment, info = feature_transform(sums['outer'], masses['outer'], RIDGE)
    pooled = (sums['paired_inner']+sums['generated_inner'])/(masses['paired_inner']+masses['generated_inner'])
    moments = [pooled, outer_moment, outer_moment, sums['paired_inner']/masses['paired_inner'],
               sums['generated_inner']/masses['generated_inner']]
    fixed = architecture.transforms(a.trial)
    old = [np.eye(676), np.eye(676), np.eye(676), fixed['paired'].cpu().numpy(), fixed['generated'].cpu().numpy()]
    new = [old[0], outer, outer, old[3], old[4]]
    return moments, old, new, dict(outer=info, sample_counts=counts, target_free=True)


def source_gradients(model, item, gate, gen):
    params = core_parameters(model); vectors = {}; values = {}
    def collect(parts):
        for i, (name, loss) in enumerate(parts.items()):
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite objective')
            gradients = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=i+1 < len(parts))
            vectors[name] = pack_gradients(gradients, params); values[name] = float(loss.detach())
    def protect(output, baseline):
        if (not torch.isfinite(output).all() or not torch.equal(output[gate == 0], baseline[gate == 0])
                or float((abs(output-baseline)-.15*abs(gate)).max()) > 1e-6):
            raise RuntimeError('Protection/cumulative cap failed')
    batch = {k: item[k][None].cuda().float() for k in ['target','lesion','boundary','far','interior']}
    f = item['features'][None].cuda(); base = torch.tanh(model.base(f)).detach()
    pred = model.core_forward(f, gate, purpose='paired'); protect(pred, base)
    original, _ = full_loss(pred, batch, 'B1_original')
    collect({'core_paired_photo': original+roi_mean(abs(pred-batch['target']), batch['boundary'])})
    displacement = architecture.branch.displacement_loss(model, f, gate, batch['target'], batch['boundary'], purpose='paired')
    collect({'paired_displacement': displacement})
    pred = model(f, gate, purpose='paired'); protect(pred, base)
    original, _ = full_loss(pred, batch, 'B1_original'); boundary = roi_mean(abs(pred-batch['target']), batch['boundary'])
    collect({'actual_paired_boundary': boundary, 'actual_paired_global': abs(pred-batch['target']).mean(),
             'actual_paired_photo': original+boundary})
    outputs = []; baselines = []; bg = []; st = []; ds = []
    for variant in [0, 1]:
        gf = gen['features'][variant:variant+1].cuda(); baseline = torch.tanh(model.base(gf)).detach()
        output = model(gf, gate, purpose='generated'); protect(output, baseline)
        background, structure = generated.generated_losses(output, batch['target'],
            item['outer_band'][None, None].cuda().float(), batch['boundary'], gate)
        displacement = architecture.branch.displacement_loss(model, gf, gate, batch['target'], batch['boundary'], purpose='generated')
        outputs.append(output); baselines.append(baseline); bg.append(background); st.append(structure); ds.append(displacement)
    discrepancy = diversity_loss(*outputs, *baselines, gate)
    whole = abs(outputs[0]-outputs[1]).mean()/abs(baselines[0]-baselines[1]).mean().clamp_min(1e-8)
    collect({'generated_background': sum(bg)/2, 'generated_structure': sum(st)/2,
             'generated_displacement': sum(ds)/2, 'whole_diversity_ratio': whole, 'difference_discrepancy': discrepancy})
    names = ['core_paired_photo', 'paired_displacement', 'generated_background', 'generated_structure', 'generated_displacement']
    vectors['core_total'] = sum(vectors[n] for n in names); values['core_total'] = sum(values[n] for n in names)
    return vectors, values


def run(a):
    shared.setup(); architecture.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes'] != dependencies(a) or (a.out/'RESULT.json').exists(): raise RuntimeError('Identity changed or existing result')
    prior = json.loads((a.diagnostic/'CASES_PRIVATE.json').read_text())
    if prior['sources'] != reg['fit_check']: raise RuntimeError('Prior source order changed')
    reproduction = 0.
    cache = generated.cache_records(a); moments, old, new, info = input_moments(a, spec, reg, cache)
    ae = shared.base_model(a); head = tail_model(ae); del ae
    rows = {}; details = {}; direction_payload = {}; summary = {}
    for seed in reg['training_seeds']:
        model = load_model(a, head, seed); snap = {k: v.detach().clone() for k,v in model.state_dict().items()}
        gradients = {'core_total': np.zeros((5, 676)), 'difference_discrepancy': np.zeros((5, 676))}
        rows[str(seed)] = []; details[str(seed)] = []; directions = {}; stats = {}
        for split in ['fit_solve', 'fit_check']:
            for n, source in enumerate(reg[split], 1):
                item = shared.cache_item(spec, source, 'fit'); gate = architecture.transport.transport_gate(item)
                gen = generated.generated_item(a, spec, source, cache)
                vectors, values = source_gradients(model, item, gate, gen)
                if split == 'fit_solve':
                    for k in gradients: gradients[k] += vectors[k]/len(reg[split])
                else:
                    name = 'seed'+str(seed)[-2:]
                    for metric, purpose, key in [('actual_paired_boundary','paired','boundary_l1'),
                            ('actual_paired_global','paired','global_l1'), ('whole_diversity_ratio','generated','whole_diversity_ratio')]:
                        reproduction = max(reproduction, abs(values[metric]-prior['metrics'][purpose][name][n-1][key]))
                    if reproduction > 2e-7: raise RuntimeError('Actual fixed-model score failed to reproduce')
                    row = {name+'__'+metric: float(np.sum(direction*gradient)) for name,direction in directions.items() for metric,gradient in vectors.items()}
                    if not all(np.isfinite(v) for v in row.values()): raise RuntimeError('Nonfinite derivatives')
                    rows[str(seed)].append(row); details[str(seed)].append({'values': values, 'gradients': {k:v.tolist() for k,v in vectors.items()}})
                    dump(a.out/'CASES_PRIVATE.json', {'fit_check_sources': reg['fit_check'], 'derivatives': rows,
                        'details': details, 'protocol_sha256': sha(a.out/'PROTOCOL.json')})
                print(f'OUTER DIVERSITY {seed} {split} {n}/16', flush=True)
            if split == 'fit_solve':
                for name, coords, gradient in [(DIRECTIONS[0], old, gradients['core_total']),
                        (DIRECTIONS[1], new, gradients['core_total']),
                        (DIRECTIONS[2], new, gradients['core_total']+gradients['difference_discrepancy'])]:
                    directions[name], rms = normalized_direction(gradient, coords, moments)
                    stats[name] = dict(unnormalized_raw_rms=rms, normalized_raw_rms=float(np.sqrt(sum(v@m@v for v,m in zip(directions[name],moments))/5)),
                        solve_core_derivative=float(np.sum(directions[name]*gradients['core_total'])),
                        solve_discrepancy_derivative=float(np.sum(directions[name]*gradients['difference_discrepancy'])))
                direction_payload[str(seed)] = {'directions': directions, 'mean_gradients': gradients}
                torch.save({'moments': moments, 'current_coordinates': old, 'proposed_coordinates': new, 'seeds': direction_payload,
                    'protocol_sha256': sha(a.out/'PROTOCOL.json')}, a.out/'DIRECTIONS_PRIVATE.pt')
        if any(not torch.equal(v, snap[k]) for k,v in model.state_dict().items()): raise RuntimeError('Model changed')
        rr = rows[str(seed)]
        summary[str(seed)] = dict(solve_directions=stats, check_derivatives=summarize(rr),
            check_mean={k: float(np.mean([r[k] for r in rr])) for k in rr[0]},
            check_negative_count={k: sum(r[k] < 0 for r in rr) for k in rr[0]},
            check_positive_count={k: sum(r[k] > 0 for r in rr) for k in rr[0]})
        del model, snap
    if reg['hashes'] != dependencies(a): raise RuntimeError('Source dependencies changed')
    dump(a.out/'RESULT.json', dict(status='FIT_ONLY_TWO_SEED_OUTER_DIVERSITY_GRADIENT_STUDY',
        fit_solve_sources=16, fit_check_sources=16, seeds=summary, moments=info,
        optimizer_updates=0, coefficient_fits=0, direction_steps=0, fixed_models_exact=True,
        protection_and_cap='PASS', prior_score_reproduction_maxabs=reproduction, protocol_sha256=sha(a.out/'PROTOCOL.json'),
        cases_sha256=sha(a.out/'CASES_PRIVATE.json'), directions_sha256=sha(a.out/'DIRECTIONS_PRIVATE.pt'), limits=reg['limits']))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['register', 'evaluate'])
    for name in ['asset-root','trial','diagnostic','independent','out']: p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); (register if a.mode == 'register' else run)(a)
