"""Flatten actual accepted aggregate intervals; preserve per-seed pairing."""
from pathlib import Path
import json,csv
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'paper/source_data';out.mkdir(parents=True,exist_ok=True)
rows=[]
for scope in ['tune','audit']:
 for seed in [20260920,20260921]:
  stem=('TUNE_AGGREGATE'+('' if seed==20260920 else '_SEED20260921')) if scope=='tune' else f'AUDIT_AGGREGATE_SEED{seed}'
  a=json.loads((ROOT/f'evidence/repair19/{stem}.json').read_text())
  for family,arms in a['metrics'].items():
   for arm,metrics in arms.items():
    for metric,values in metrics.items():
     for effect,summary in values.items():
      if isinstance(summary,dict) and 'median' in summary:
       ci=summary.get('source_bootstrap_95ci',[None,None]);rows.append(dict(scope=scope,seed=seed,family=family,arm=arm,metric=metric,effect=effect,median=summary['median'],ci95_low=ci[0],ci95_high=ci[1],minimum=summary.get('min'),maximum=summary.get('max'),n_sources=summary.get('n_sources'),experimental_unit='source case; seeds are repeated fits'))
with (out/'ALL_ACCEPTED_METRICS.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('AGGREGATE_ROWS',len(rows))
