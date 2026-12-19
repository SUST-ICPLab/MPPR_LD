"""Publish only source-aggregated repair evidence; retain private source tables."""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from server_diagnosis import dump,sha
from repair_decoder_trial import gates,protocol,private_path


def interval(values,seed=20260920):
    x=np.asarray(values,dtype=float)
    if not np.isfinite(x).all():raise RuntimeError('Nonfinite summary input')
    rng=np.random.default_rng(seed)
    medians=np.median(x[rng.integers(0,len(x),size=(10000,len(x)))],axis=1)
    return {'median':float(np.median(x)),'source_bootstrap_95ci':np.quantile(medians,[.025,.975]).tolist(),
        'min':float(x.min()),'max':float(x.max()),'n_sources':len(x)}


def summarize(trial,split,seed,out):
    spec=protocol(trial);report=trial/f'evaluation_{split}_seed{seed}'
    if not (report/'COMPLETE.json').exists():raise RuntimeError('Evaluation incomplete')
    complete=json.loads((report/'COMPLETE.json').read_text())
    if complete['sources']!=len(spec['splits'][split]):raise RuntimeError('Incomplete source count')
    result={'status':'EXPLORATORY_REPAIR_EVIDENCE_NOT_MODEL_PROMOTION',
        'split':split,'seed':seed,'n_sources':complete['sources'],'arms':complete['arms'],
        'claim_boundary':spec['split_boundary'],'protocol_sha256':sha(trial/'PROTOCOL.json'),
        'generated_payload_sha256':complete['generated_payload_sha256'],'metrics':{},'gates':{},
        'engineering_screen_not_clinical_margin':spec['engineering_screen_not_clinical_margin'],
        'bootstrap_note':'Pointwise descriptive intervals from adaptation holdout sources, not external inference or simultaneous testing.'}
    frames=[]
    if 'arm_meaning' in spec:result['arm_meaning']=spec['arm_meaning']
    if 'budget_note' in spec:result['budget_note']=spec['budget_note']
    for label,file in [('paired','PAIRED_CASES.csv'),('generated','GENERATED_CASES.csv')]:
        frame=pd.read_csv(report/file,dtype={'source':str});frames.append(frame)
        b=frame[frame.arm=='B0'].set_index('source',verify_integrity=True)
        if set(b.index)!=set(spec['splits'][split]):raise RuntimeError('Source split mismatch')
        values={}
        for arm in complete['arms']:
            x=frame[frame.arm==arm].set_index('source',verify_integrity=True).loc[b.index]
            if not np.isfinite(x.select_dtypes(include='number').to_numpy()).all():raise RuntimeError('Invalid metric')
            values[arm]={}
            for metric in x.select_dtypes(include='number').columns:
                values[arm][metric]={'absolute':interval(x[metric]),'paired_change_vs_B0':interval(x[metric]-b[metric])}
                if label=='paired' and metric.endswith('_l1'):
                    ratio=x[metric]/np.maximum(b[metric],1e-8)
                    values[arm][metric]['ratio_vs_B0']=interval(ratio)
                    values[arm][metric]['cases_worse_by_more_than_2pct']=int((ratio>1.02).sum())
        result['metrics'][label]=values
    for arm in complete['arms']:
        if arm not in ['B0','B1_original']:result['gates'][arm]=gates(*frames,arm)
    orders=[];runs={}
    for arm in complete['arms']:
        if arm=='B0':continue
        directory=trial/f'{arm}_seed{seed}'
        logs=pd.read_csv(directory/'TRAIN_LOG.csv',dtype={'source':str})
        if len(logs)!=spec['updates'] or not set(logs.source)<=set(spec['splits']['fit']):raise RuntimeError('Training scope violation')
        orders.append(logs.source.tolist())
        runs[arm]=json.loads((directory/'TRAIN_COMPLETE.json').read_text())
        if sha(directory/'head.pt')!=runs[arm]['head_sha256']:raise RuntimeError('Head identity changed')
    if any(order!=orders[0] for order in orders):raise RuntimeError('Control training order mismatch')
    result['training']=runs;result['same_budget_and_order_verified']=True
    result['all_candidate_gates_passed']={a:g['pass'] for a,g in result['gates'].items()}
    if out.exists():raise RuntimeError('Refusing to replace prior aggregate')
    dump(out,result)
    print(json.dumps({'output':str(out),'candidate_pass':result['all_candidate_gates_passed']},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trial',type=Path,required=True);p.add_argument('--split',choices=['tune','audit'],required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();private_path(a.trial);summarize(a.trial,a.split,a.seed,a.out)
