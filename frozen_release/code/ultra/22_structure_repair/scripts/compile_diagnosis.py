"""Add AE/oracle shape measurements and compile source-paired diagnosis."""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import nibabel as nib
import numpy as np
import pandas as pd
from audit_harmonized_morphology import read, shape, frozen_anatomical_support, sha


def effect(values, rng):
    x=np.asarray(values,dtype=float)
    boot=np.median(x[rng.integers(len(x),size=(5000,len(x)))],axis=1)
    return {'n_sources':len(x),'median':float(np.median(x)),
        'ci95':[float(v) for v in np.percentile(boot,[2.5,97.5])],
        'min':float(x.min()),'max':float(x.max())}


def main(args):
    if args.out.exists():raise RuntimeError('Output exists')
    summary=json.loads((args.diagnosis/'SUMMARY.json').read_text())
    if summary['status']!='COMPLETE_DIAGNOSTIC_NOT_TRAINING_OR_QUALITY_PROMOTION':raise RuntimeError('Diagnosis incomplete')
    base=args.asset_root/'code/ultra'
    real=pd.read_csv(base/'21_top_journal_validation/evaluation/step21_internal_manifest/INTERNAL_TRAIN_VAL_MANIFEST.csv',dtype=str)
    if not set(real.split)<={'train','val'}:raise RuntimeError('Unexpected split')
    real=real[real.split=='train']
    ref=pd.read_csv(base/'16c_multiscale_latent_diffusion/dataset/case_contract_audit.csv',dtype=str).set_index('subject_id')
    old=pd.read_csv(args.morphology/'PRIVATE_CASE_METRICS.csv',dtype={'source':str,'variant':str})
    rows=[]
    for n,row in enumerate(real.to_dict('records'),1):
        source=row['subject_id'];raw=read(args.asset_root,row['image_path'],row['image_sha256'])
        lesion=read(args.asset_root,row['mask_path'],ref.loc[source,'mask_sha256'])>0
        domain=(raw!=0)|lesion
        for group in ['A','O']:
            path=args.diagnosis/'images'/f'{source}_{group}.nii.gz'
            if not path.exists():
                if group=='A':raise RuntimeError('Missing AE output')
                continue
            image=nib.load(str(path)).get_fdata(dtype=np.float32)
            mask=frozen_anatomical_support(image,lesion,.01)
            for mode,support in [('full',mask),('source_nonzero_domain',mask&domain)]:
                rows.append({'source':source,'group':group,'variant':'0','domain':mode,**shape(support)})
        print(f'AE_ORACLE_SHAPE {n}/56',flush=True)
    frame=pd.concat([old,pd.DataFrame(rows)],ignore_index=True)
    args.out.mkdir(parents=True)
    frame.to_csv(args.out/'PRIVATE_MORPHOLOGY_CASES.csv',index=False)
    rng=np.random.default_rng(20260920)
    metrics=[c for c in frame if c not in {'source','group','variant','domain'}]
    aggregate={}
    for domain in ['full','source_nonzero_domain']:
        d=frame[frame.domain==domain]
        med=d.groupby(['source','group'])[metrics].median().reset_index()
        result={}
        for left,right in [('R_normalized','A'),('A','G'),('R_normalized','G')]:
            a=med[med.group==left].set_index('source');b=med[med.group==right].set_index('source').loc[a.index]
            result[left+'_to_'+right]={c:effect(b[c]-a[c],rng) for c in metrics}
        # Oracle uses variant-0 noise; compare with variant 0, not a two-variant median.
        o=d[d.group=='O'].set_index('source')
        result['oracle_matched_variant0']={}
        for left,right in [('R_normalized','O'),('A','O'),('O','G')]:
            a=d[(d.group==left)&(d.variant.astype(str)=='0')].set_index('source').loc[o.index]
            b=d[(d.group==right)&(d.variant.astype(str)=='0')].set_index('source').loc[o.index]
            result['oracle_matched_variant0'][left+'_to_'+right]={c:effect(b[c]-a[c],rng) for c in metrics}
        aggregate[domain]=result
    intensity=pd.read_csv(args.diagnosis/'CASE_METRICS.csv',dtype={'source':str,'variant':str})
    cols=[c for c in intensity if c not in {'source','group','variant'}]
    med=intensity.groupby(['source','group'])[cols].median().reset_index()
    contrasts={}
    for left,right in [('R_normalized','A'),('A','G'),('R_normalized','G')]:
        a=med[med.group==left].set_index('source');b=med[med.group==right].set_index('source').loc[a.index]
        contrasts[left+'_to_'+right]={c:effect(b[c]-a[c],rng) for c in cols if c.startswith('outside_') or c=='lesion_signed_contrast'}
    result={'status':'COMPLETE_EXPLORATORY_LOCALIZATION','train_sources':56,'oracle_sources':len(o),
        'morphology_effects':aggregate,'intensity_effects':contrasts,
        'oracle_q_max_abs':max(x['q_max_abs'] for x in summary['oracle_checks']),
        'geometry_mismatches':summary['geometry_mismatches'],
        'reexported_G_arrays_verified_unchanged':summary['reexported_G_arrays_verified_unchanged'],
        'diagnosis_runtime_seconds':summary['runtime_seconds'],'diagnosis_peak_gpu_gb':summary['peak_gpu_gb'],
        'script_sha256':sha(Path(__file__)),
        'limitations':'Training-source exploratory analysis; source support is a proxy. Oracle sample has four preselected sources and one matched noise variant. No independent tissue masks, formal expert review, downstream test, or model update.'}
    (args.out/'AGGREGATE.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('COMPILE_COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['asset-root','diagnosis','morphology','out']:p.add_argument('--'+name,type=Path,required=True)
    main(p.parse_args())
