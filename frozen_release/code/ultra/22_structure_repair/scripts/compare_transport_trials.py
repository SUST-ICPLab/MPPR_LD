"""Descriptive matched-source comparison after two complete transport screens.

Never selects a checkpoint, changes acceptance, or opens audit data.
"""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from repair_decoder_trial import protocol, private_path
from server_diagnosis import dump, sha

METRICS = {
    'paired': ['global_l1', 'lesion_l1', 'boundary_l1', 'interior_l1',
               'independent_asd_vox', 'independent_hd95_vox'],
    'generated': ['outer_absolute_error', 'independent_asd_vox', 'independent_hd95_vox',
                  'boundary_excess', 'support_delta'],
}


def compare(a):
    private_path(a.out.parent)
    if a.out.exists(): raise RuntimeError('Refusing comparison overwrite')
    specs = [protocol(p) for p in [a.previous, a.current]]
    if specs[0]['splits'] != specs[1]['splits'] or specs[0]['hashes'] != specs[1]['hashes']:
        raise RuntimeError('Different sources or frozen base')
    identities = {}; results = {}; reproducibility = {}
    for name, trial in [('previous', a.previous), ('current', a.current)]:
        folder = trial/f'evaluation_tune_seed{a.seed}'
        verify = json.loads((trial/'VERIFICATION.json').read_text())
        if not verify['records_verified'] or verify['protocol_sha256'] != sha(trial/'PROTOCOL.json'):
            raise RuntimeError('Trial records not verified')
        selection = json.loads((trial/'SELECTION.json').read_text())
        supplemental = json.loads((trial/'SUPPLEMENTAL_SAFETY.json').read_text())
        complete = json.loads((folder/'COMPLETE.json').read_text())
        if complete['seed'] != a.seed or verify['seed'] != a.seed or supplemental['seed'] != a.seed:
            raise RuntimeError('Different seeds')
        if verify['split'] != 'tune' or supplemental['split'] != 'tune': raise RuntimeError('Not tune results')
        if supplemental['supplemental_protocol_sha256'] != sha(trial/'SUPPLEMENTAL_SAFETY_PROTOCOL.json'):
            raise RuntimeError('Supplemental identity mismatch')
        for filename, expected in verify['evaluation_files_sha256'].items():
            if sha(folder/filename) != expected: raise RuntimeError('Evaluation record changed')
        identities[name] = {key: sha(trial/key) for key in ['PROTOCOL.json', 'SELECTION.json', 'VERIFICATION.json', 'SUPPLEMENTAL_SAFETY.json']}
        results[name] = {'selection_status': selection['status'],
                         'original_checks': selection['results']['B3_boundary']['checks'],
                         'expanded_checks': selection['expanded_checks']['checks'],
                         'supplemental_checks': supplemental['checks'],
                         'whole_diversity_vs_B0_median': supplemental['whole_volume_diversity_ratio']['median'],
                         'editable_band_diversity_vs_B0_median': supplemental['editable_band_diversity_ratio_descriptive']['median'],
                         'across_source_spread_vs_B0': supplemental['across_source_mean_voxel_std_ratio']}
    comparisons = {}
    for kind, filename in [('paired', 'PAIRED_CASES.csv'), ('generated', 'GENERATED_CASES.csv')]:
        frames = [pd.read_csv(p/f'evaluation_tune_seed{a.seed}'/filename, dtype={'source': str}) for p in [a.previous, a.current]]
        expected_sources = set(specs[0]['splits']['tune'])
        for frame in frames:
            for arm in ['B0', 'B1_original', 'B3_boundary']:
                subset = frame[frame.arm == arm]
                if set(subset.source) != expected_sources or subset.source.duplicated().any(): raise RuntimeError('Source mismatch')
                if not np.isfinite(subset.select_dtypes(include='number')).all().all(): raise RuntimeError('Nonfinite metric')
        for arm in ['B0', 'B1_original']:
            x, y = [f[f.arm == arm].set_index('source').sort_index().select_dtypes(include='number') for f in frames]
            if list(x.columns) != list(y.columns): raise RuntimeError('Metric columns changed')
            difference = float(abs(x-y).to_numpy().max())
            reproducibility[kind+'_'+arm+'_metric_maxabs'] = difference
            if difference > 2e-7: raise RuntimeError('Unchanged baseline/control metrics do not reproduce')
        x, y = [f[f.arm == 'B3_boundary'].set_index('source').sort_index() for f in frames]
        base = frames[0][frames[0].arm == 'B0'].set_index('source').sort_index()
        metrics = {}
        for key in METRICS[kind]:
            old, new, baseline = [f[key].to_numpy() for f in [x, y, base]]
            if key in ['boundary_excess', 'support_delta']: old, new, baseline = abs(old), abs(new), abs(baseline)
            delta = new-old
            metrics[key] = {'previous_median': float(np.median(old)), 'current_median': float(np.median(new)),
                'previous_vs_B0_median_ratio': float(np.median(old/np.maximum(baseline, 1e-8))),
                'current_vs_B0_median_ratio': float(np.median(new/np.maximum(baseline, 1e-8))),
                'current_vs_previous_median_ratio': float(np.median(new/np.maximum(old, 1e-8))),
                'median_paired_difference': float(np.median(delta)), 'previous_worst': float(old.max()), 'current_worst': float(new.max()),
                'sources_better': int((delta < -1e-8).sum()), 'sources_worse': int((delta > 1e-8).sum()),
                'sources_equal_tolerance1e8': int((abs(delta) <= 1e-8).sum())}
        comparisons[kind] = metrics
    dump(a.out, {'status': 'DESCRIPTIVE_MATCHED_TRIAL_COMPARISON_NOT_PROMOTION', 'n_sources': len(expected_sources),
        'seed': a.seed, 'split': 'tune', 'implementation_sha256': sha(Path(__file__)), 'identities': identities,
        'unchanged_metric_reproduction': reproducibility, 'screens': results, 'candidate_comparison': comparisons,
        'limits': 'Repeatedly reused adaptive tune sources. No independent generalization claim, no causal isolation of capacity from specialization. Signed bias/support use absolute values here; original gates remain authoritative. No selection or audit access.'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['previous', 'current', 'out']: p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--seed', type=int, default=20260920); compare(p.parse_args())
