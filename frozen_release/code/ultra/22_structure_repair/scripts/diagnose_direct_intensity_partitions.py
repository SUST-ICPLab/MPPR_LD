"""Fixed trial15 partition diagnosis on original16 fit-check sources.

No optimization, new fitting, mixture search, or tune/audit images.
"""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
import repair_direct_intensity_trial as architecture
import repair_paired_intensity_trial as previous_architecture
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_decoder_trial import protocol, private_path, tail_model, full_loss, roi_mean
from diagnose_paired_intensity_coupling import checkpoint, measure
from independent_boundary_metrics import otsu_contour
from diagnose_edge_position import summarize
from server_diagnosis import dump, sha

REPLACEMENTS = {
    'paired_intensity14': ('intensity.inner.paired.',),
    'generated_intensity14': ('intensity.inner.generated.',),
    'outer_intensity14': ('intensity.outer.',),
    'transport14': ('inner_transport.', 'outer_transport.'),
}
ARMS = ['B0', 'control07', 'trial14', 'trial15'] + list(REPLACEMENTS)


def recombine_states(state14, state15):
    mapped = architecture.map_previous_state(state14)
    if set(mapped) != set(state15): raise RuntimeError('Incompatible state schema')
    states = {'mapped14': {k: v.clone() for k, v in mapped.items()},
              'trial15': {k: v.clone() for k, v in state15.items()}}
    for name, prefixes in REPLACEMENTS.items():
        states[name] = {k: (mapped[k] if k.startswith(prefixes) else v).clone() for k, v in state15.items()}
    return states


def dependencies(a):
    files = {'implementation': Path(__file__), 'architecture': Path(architecture.__file__),
        'previous_architecture': Path(previous_architecture.__file__)}
    for name in ['diagnose_paired_intensity_coupling.py', 'repair_decoder_trial.py',
                 'independent_boundary_metrics.py', 'diagnose_edge_position.py']:
        files[name] = Path(__file__).with_name(name)
    for label, trial in [('current', a.trial), ('previous', a.previous)]:
        for name in ['PROTOCOL.json', 'SELECTION.json', 'VERIFICATION.json', 'SUPPLEMENTAL_SAFETY.json',
                     'B3_boundary_seed20260920/head.pt', 'B3_boundary_seed20260920/TRAIN_COMPLETE.json',
                     'B1_original_seed20260920/head.pt', 'B1_original_seed20260920/TRAIN_COMPLETE.json']:
            files[label+'_'+name] = trial/name
    files['matched_comparison'] = a.trial/'PREVIOUS_TRIAL_COMPARISON.json'
    return {k: sha(v) for k, v in files.items()}


def register(a):
    private_path(a.out); architecture.install(a.trial); previous_architecture.install(a.previous)
    spec = protocol(a.trial); previous = protocol(a.previous)
    selection = json.loads((a.trial/'SELECTION.json').read_text())
    verification = json.loads((a.trial/'VERIFICATION.json').read_text())
    safety = json.loads((a.trial/'SUPPLEMENTAL_SAFETY.json').read_text())
    comparison = json.loads((a.trial/'PREVIOUS_TRIAL_COMPARISON.json').read_text())
    failed = [k for k,v in selection['results']['B3_boundary']['checks'].items() if not v]
    if (spec['splits'] != previous['splits'] or selection['selected'] is not None
        or failed != ['beats_equal_budget_control'] or not selection['expanded_checks']['pass']
        or not verification['records_verified'] or not verification['direct_inner_intensity_exclusion_verified']
        or not verification['native_fold_recomputed_exact'] or verification['protocol_sha256'] != sha(a.trial/'PROTOCOL.json')
        or safety['checks']['every_source_whole_volume_diversity_preserved']
        or any(comparison['unchanged_metric_reproduction'].values())):
        raise RuntimeError('Completed failed trial15 required')
    a.out.mkdir(exist_ok=False)
    dump(a.out/'PROTOCOL.json', dict(status='REGISTERED_BEFORE_FIXED_TRIAL15_PARTITION_DIAGNOSIS',
        hashes=dependencies(a), sources=spec['splits']['fit'][1::2], arms=ARMS, generated_variants=[0,1],
        optimizer_updates=0, new_fits=0, replacements=REPLACEMENTS, mapping_tolerance=2e-6,
        assertions='Use original14 outputs for reference metrics; mapped14 numerical parity <=2e-6. Control mapping exact. Each swapped purpose intensity leaves opposite-purpose output exact; outer intensity leaves inner output exact. Protected voxels exact and original single cumulative cap for every arm. No source checkpoint mutation.',
        measurements='Paired original AE and AE+boundary objectives; inner/outer/protected boundary contributions; generated background/automatic ASD and two-variant whole/band/interior differences. Same16fit-check sources as earlier diagnostics.',
        decision='Localize trial15 paired regression and diversity decline among direct paired intensity, direct generated intensity, shared outer intensity, and transport changes. Fixed replacement associations do not establish optimizer causality or justify a new trained candidate alone.',
        limits='All16fit sources previously seen by models. No new fitting, optimization, tune/audit images, coefficient scaling search, full null-response screen, or promotion. Generated global/pixel boundary error against random source MRI is descriptive, not paired reconstruction accuracy. Automatic contours are not expert anatomy.'))


def run(a):
    shared.setup(); private_path(a.out); architecture.install(a.trial); previous_architecture.install(a.previous)
    spec = protocol(a.trial); reg = json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes'] != dependencies(a) or (a.out/'RESULT.json').exists(): raise RuntimeError('Registration changed/result exists')
    if reg['sources'] != spec['splits']['fit'][1::2] or reg['arms'] != ARMS: raise RuntimeError('Scope changed')
    ae = shared.base_model(a); head = tail_model(ae); del ae
    state14 = checkpoint(a.previous, 'B3_boundary'); state15 = checkpoint(a.trial, 'B3_boundary')
    states = recombine_states(state14, state15); states['control07'] = checkpoint(a.trial, 'B1_original')
    models = {}
    for arm, state in states.items():
        models[arm] = architecture.DirectIntensityAdapter(head).eval(); models[arm].delta.load_state_dict(state)
    original14 = previous_architecture.PairedIntensityAdapter(head).eval(); original14.delta.load_state_dict(state14)
    original_control = previous_architecture.PairedIntensityAdapter(head).eval()
    original_control.delta.load_state_dict(checkpoint(a.previous, 'B1_original')); del head
    records = generated.cache_records(a)
    rows = {purpose: {arm: [] for arm in ARMS} for purpose in ['paired','generated']}
    mapping_max = 0.; control_max = 0.
    with torch.no_grad():
        for n, source in enumerate(reg['sources'], 1):
            item = shared.cache_item(spec, source, 'fit'); gate = architecture.transport.transport_gate(item)
            gn = gate[0,0].cpu().numpy(); target = item['target'][0].numpy()
            boundary = item['boundary'][0].numpy().astype(bool); outer = item['outer_band'].numpy().astype(bool)
            inside = item['interior'][0].numpy().astype(bool); reference, _ = otsu_contour(target)
            batch = {k: item[k][None].cuda().float() for k in ['target','lesion','boundary','far','interior']}
            gen = generated.generated_item(a, spec, source, records)
            arrays = {arm: [] for arm in ARMS}; gen_metrics = {arm: [] for arm in ARMS}; paired = {}
            for purpose, feature in [('paired',item['features']),('generated',gen['features'][0]),('generated',gen['features'][1])]:
                f = feature[None].cuda()
                outputs = {arm: model(f,gate,purpose=purpose) for arm,model in models.items() if arm != 'mapped14'}
                outputs['B0'] = torch.tanh(models['trial15'].base(f))
                outputs['trial14'] = original14(f,gate,purpose=purpose)
                difference = float(abs(models['mapped14'](f,gate,purpose=purpose)-outputs['trial14']).max())
                mapping_max = max(mapping_max,difference)
                if difference > reg['mapping_tolerance']: raise RuntimeError('Mapping14 exceeded tolerance')
                difference = float(abs(outputs['control07']-original_control(f,gate,purpose=purpose)).max())
                control_max = max(control_max,difference)
                if difference != 0: raise RuntimeError('Control changed')
                for arm, active in [('paired_intensity14','paired'),('generated_intensity14','generated')]:
                    if not torch.equal(outputs[arm][gate <= 0],outputs['trial15'][gate <= 0]): raise RuntimeError('Inner swap changed outer')
                    if purpose != active and not torch.equal(outputs[arm],outputs['trial15']): raise RuntimeError('Opposite-purpose swap changed output')
                if not torch.equal(outputs['outer_intensity14'][gate >= 0],outputs['trial15'][gate >= 0]): raise RuntimeError('Outer swap changed inner')
                for arm, output in outputs.items():
                    if (not torch.isfinite(output).all() or not torch.equal(output[gate == 0],outputs['B0'][gate == 0])
                        or float((abs(output-outputs['B0'])-.15*abs(gate)).max()) > 1e-6):
                        raise RuntimeError('Protection/finite/single-cap failure')
                    array = output[0,0].cpu().numpy(); value = measure(array,target,boundary,outer,gn,reference)
                    if purpose == 'paired':
                        loss,_ = full_loss(output,batch,'B1_original')
                        value.update(paired_original_objective=float(loss),
                            paired_photometric_objective=float(loss+roi_mean(abs(output-batch['target']),batch['boundary'])))
                        paired[arm] = value
                    else:
                        arrays[arm].append(array); gen_metrics[arm].append(value)
            generated_values = {}
            for arm in ARMS:
                value = {k: float(np.median([x[k] for x in gen_metrics[arm]])) for k in gen_metrics[arm][0]}
                difference = abs(arrays[arm][0]-arrays[arm][1])
                value.update(whole_diversity=float(difference.mean()),band_diversity=float(difference[gn != 0].mean()),interior_diversity=float(difference[inside].mean()))
                generated_values[arm] = value
            for purpose, values in [('paired',paired),('generated',generated_values)]:
                for arm,value in values.items():
                    row = dict(value)
                    for anchor in ['B0','control07','trial14','trial15']:
                        row.update({k+'_ratio_vs_'+anchor: v/max(values[anchor][k],1e-8) for k,v in value.items()})
                    rows[purpose][arm].append(row)
            dump(a.out/'CASES_PRIVATE.json',dict(sources=reg['sources'][:n],metrics=rows))
            print(f'DIRECT INTENSITY PARTITION {n}/{len(reg["sources"])}',flush=True)
    if reg['hashes'] != dependencies(a): raise RuntimeError('Source evidence changed')
    comparisons = {}
    for purpose, arms in rows.items():
        keys = ['global_l1','boundary_l1','outer_l1','asd']
        if purpose == 'paired': keys += ['paired_original_objective','paired_photometric_objective']
        comparisons[purpose] = {arm:{key:dict(
            lower=sum(x[key]<y[key]-1e-8 for x,y in zip(values,arms['trial15'])),
            higher=sum(x[key]>y[key]+1e-8 for x,y in zip(values,arms['trial15'])))
            for key in keys} for arm,values in arms.items()}
    dump(a.out/'RESULT.json',dict(status='FIT_ONLY_FIXED_TRIAL15_PARTITION_DIAGNOSIS',n_fit_sources=len(reg['sources']),
        generated_variants=[0,1],new_fits=0,optimizer_updates=0,original14_mapping_maxabs=mapping_max,
        control_mapping_maxabs=control_max,purpose_and_side_isolation_exact=True,protection_and_cap='PASS',
        source_checkpoint_records_unchanged=True,protocol_sha256=sha(a.out/'PROTOCOL.json'),
        metrics={purpose:{arm:summarize(values) for arm,values in arms.items()} for purpose,arms in rows.items()},
        comparison_counts_vs15=comparisons,limits=reg['limits']))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['register','evaluate'])
    for name in ['asset-root','previous','trial','out']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();(register if a.mode=='register' else run)(a)

