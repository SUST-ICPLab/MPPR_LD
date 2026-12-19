"""Complete diagnostic aggregation from immutable per-source scores.

The registered diagnostic passes scalar lists to a dictionary-row summarizer.
Its image scoring and fixed-model checks complete before this aggregation-only
TypeError. Preserve original implementation, exit and rows; do not rescore or
refit. Register this exact summary correction before collecting final output.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys
sys.dont_write_bytecode=True
from types import SimpleNamespace
import numpy as np
import diagnose_seed_sensitivity as original
from server_diagnosis import sha,dump


def register(a):
    reg=json.loads((a.out/'PROTOCOL.json').read_text())
    if reg['hashes']!=original.dependencies(a):raise RuntimeError('Original identity changed')
    target=a.out/'AGGREGATION_FIX_PROTOCOL.json'
    if target.exists() or (a.out/'RESULT.json').exists():raise RuntimeError('Refusing overwrite')
    dump(target,{'status':'REGISTERED_SUMMARY_TYPE_CORRECTION_ONLY',
        'original_protocol_sha256':sha(a.out/'PROTOCOL.json'),
        'original_implementation_sha256':sha(Path(original.__file__)),
        'implementation_sha256':sha(Path(__file__)),
        'issue':'The original dictionary-row summarize helper was called once per scalar metric, with a list of floats. All image scoring, per-case runtime assertions and model-snapshot checks precede the failing aggregate expression.',
        'correction':'Apply median/min/max to each scalar metric over all16registered cases. All scores, comparisons, source scope, weights and thresholds stay unchanged.',
        'optimizer_updates':0,'new_fits':0,'image_rescoring':False,'required_sources':16})


def run(a):
    reg=json.loads((a.out/'PROTOCOL.json').read_text());fix=json.loads((a.out/'AGGREGATION_FIX_PROTOCOL.json').read_text())
    if (reg['hashes']!=original.dependencies(a) or fix['original_protocol_sha256']!=sha(a.out/'PROTOCOL.json')
            or fix['implementation_sha256']!=sha(Path(__file__)) or (a.out/'RESULT.json').exists()):
        raise RuntimeError('Changed identity or prior result')
    terminal=json.loads(a.exit_record.read_text());log=a.log.read_text()
    if (terminal['exit_code']!=1 or 'SEED COMPONENT DIAGNOSIS 16/16' not in log
            or "TypeError: 'float' object is not iterable" not in log
            or 'aggregate=' not in log):
        raise RuntimeError('Expected aggregation-only terminal error with all image scoring complete')
    cases=json.loads((a.out/'CASES_PRIVATE.json').read_text())
    if cases['sources']!=reg['sources'] or len(cases['sources'])!=16 or cases['protocol_sha256']!=sha(a.out/'PROTOCOL.json'):
        raise RuntimeError('Incomplete source identity')
    rows=cases['metrics'];aggregate={}
    for purpose,arms in rows.items():
        if list(arms)!=reg[purpose+'_arms']:raise RuntimeError('Arm scope changed')
        aggregate[purpose]={}
        for arm,values in arms.items():
            if len(values)!=16:raise RuntimeError('Incomplete per-source metrics')
            aggregate[purpose][arm]={}
            for key in values[0]:
                column=[v[key] for v in values]
                if not all(math.isfinite(v) for v in column):raise RuntimeError('Nonfinite metric')
                aggregate[purpose][arm][key]={'median':float(statistics.median(column)),'min':float(min(column)),'max':float(max(column))}
    ratios={}
    for name,values in rows['paired'].items():
        ratios[name]={}
        for comparator in ['B0','control20','control21','seed20','seed21']:
            ratios[name][comparator]={}
            for metric in ['boundary_l1','global_l1','photo_objective']:
                numerator=np.array([x[metric] for x in values]);denominator=np.array([x[metric] for x in rows['paired'][comparator]])
                delta=numerator-denominator
                ratios[name][comparator][metric]={'median_ratio':float(np.median(numerator/np.maximum(denominator,1e-8))),
                    'better':int((delta < -1e-8).sum()),'worse':int((delta > 1e-8).sum())}
    result={'status':'FIT_ONLY_FIXED_TWO_SEED_COMPONENT_DIAGNOSIS','n_sources':16,
        'optimizer_updates':0,'coefficient_fits':0,'fixed_models_exact':True,'protection_and_cap':'PASS',
        'residual_generated_exclusion_exact':True,'inner_outer_region_exclusion_exact':True,
        'metrics':aggregate,'paired_comparisons':ratios,'protocol_sha256':sha(a.out/'PROTOCOL.json'),
        'aggregation_fix_protocol_sha256':sha(a.out/'AGGREGATION_FIX_PROTOCOL.json'),
        'original_exit_sha256':sha(a.exit_record),'original_log_sha256':sha(a.log),
        'cases_sha256':sha(a.out/'CASES_PRIVATE.json'),'image_rescoring':False,
        'runtime_assertions_evidence':'Original immutable program reached only its final aggregation TypeError after all16case and final fixed-model assertions completed.',
        'limits':reg['limits']}
    dump(a.out/'RESULT.json',result)
    print(json.dumps({'status':'COMPLETE_FROM_VERIFIED16CASE_SCORES','result_sha256':sha(a.out/'RESULT.json')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['register','complete'])
    for name in ['trial','out','first-independent','second-independent']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['exit-record','log']:p.add_argument('--'+name,type=Path)
    a=p.parse_args();(register if a.mode=='register' else run)(a)
