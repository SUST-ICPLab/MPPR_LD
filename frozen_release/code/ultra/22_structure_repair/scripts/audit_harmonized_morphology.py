"""Post hoc shape sensitivity under shared normalization and source domain.

Reuses frozen Step21 morphology code. Reports descriptive paired effects;
does not replace frozen evidence or declare anatomical correctness.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.dont_write_bytecode = True
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

RELEASE = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(RELEASE / 'code/ultra/21_top_journal_validation/scripts'))
from morphology_topology_audit_v2 import frozen_anatomical_support, support_metrics
from morphology_topology_audit import euler_cubical, exposed_surface


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest().upper()


def read(root, value, expected):
    value=str(value).replace('\\','/')
    marker='data-new/' if 'data-new/' in value else 'code/'
    path=root/value[value.index(marker):]
    if sha(path)!=expected.upper():raise RuntimeError('Hash mismatch')
    image=nib.load(str(path)); array=image.get_fdata(dtype=np.float32)
    if array.shape!=(128,128,128) or not np.isfinite(array).all():raise RuntimeError('Invalid volume')
    return array


def shape(mask):
    lab,_=ndimage.label(mask,structure=np.ones((3,3,3),np.uint8))
    sizes=np.bincount(lab.ravel())[1:]
    if not sizes.size:raise RuntimeError('Empty support')
    largest=lab==int(sizes.argmax()+1)
    surf=exposed_surface(largest,np.ones(3))
    center=(np.asarray(mask.shape)-1)/2
    return {'support_volume_fraction':float(mask.mean()),
        'component_count_ge_min':float((sizes>=64).sum()),
        'largest_component_ratio':float(sizes.max()/mask.sum()),
        'euler_characteristic':float(euler_cubical(largest)),
        'surface_area_proxy':surf,
        'compactness':float(36*np.pi*largest.sum()**2/max(surf**3,1e-12)),
        'left_right_symmetry_dice':float(2*(largest&np.flip(largest,0)).sum()/(2*largest.sum())),
        'center_of_mass_shift':float(np.linalg.norm((np.asarray(ndimage.center_of_mass(largest))-center)/(np.asarray(mask.shape)-1)))}


def main(args):
    base=args.asset_root/'code/ultra'
    real=pd.read_csv(base/'21_top_journal_validation/evaluation/step21_internal_manifest/INTERNAL_TRAIN_VAL_MANIFEST.csv',dtype=str)
    ref=pd.read_csv(base/'16c_multiscale_latent_diffusion/dataset/case_contract_audit.csv',dtype=str).set_index('subject_id')
    syn=pd.read_csv(base/'20_generation_parameter_evaluation/evaluation/step20_new_synthetic_v1_audit/FINAL_DATASET_MANIFEST.csv',dtype=str)
    if not set(real.split)<= {'train','val'} or not syn.source_split.eq('train').all() or not syn.test_used.str.lower().isin(['0','false']).all():raise RuntimeError('Split violation')
    real=real[real.split=='train'];syn=syn[syn.branch=='lesion_conditioned']
    if len(real)!=56 or real.subject_id.nunique()!=56 or len(syn)!=112 or set(real.subject_id)!=set(syn.source_subject_id):raise RuntimeError('Cohort mismatch')
    args.out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for n,r in enumerate(real.to_dict('records'),1):
        source=r['subject_id'];raw=read(args.asset_root,r['image_path'],r['image_sha256'])
        lesion=read(args.asset_root,r['mask_path'],ref.loc[source,'mask_sha256'])>0
        lo,hi=np.percentile(raw,[1.,99.]);normalized=(np.clip(raw,lo,hi)-lo)/(hi-lo)*2.-1.
        domain=(raw!=0)|lesion
        samples=syn[syn.source_subject_id==source]
        if sorted(samples.variant.tolist())!=['0','1']:raise RuntimeError('Variant mismatch')
        images=[('R_raw',0,raw),('R_normalized',0,normalized)]
        images += [('G',s['variant'],read(args.asset_root,s['image_path'],s['image_sha256'])) for s in samples.to_dict('records')]
        for group,variant,image in images:
            support=frozen_anatomical_support(image,lesion,.01)
            for mode,mask in [('full',support),('source_nonzero_domain',support&domain)]:
                values=shape(mask)
                if mode=='full':
                    checked=support_metrics(image,np.eye(4),lesion,.01,64)
                    if any(abs(values[k]-checked[k])>1e-7 for k in values):raise RuntimeError('Metric implementation parity failed')
                rows.append({'source':source,'group':group,'variant':variant,'domain':mode,**values})
        print(f'SHAPE_CONTROL {n}/56',flush=True)
    frame=pd.DataFrame(rows); frame.to_csv(args.out/'PRIVATE_CASE_METRICS.csv',index=False)
    metrics=[c for c in frame if c not in {'source','group','variant','domain'}]
    source_frame=frame.groupby(['source','group','domain'])[metrics].median().reset_index()
    results={}
    rng=np.random.default_rng(20260920)
    for domain in ['full','source_nonzero_domain']:
        subset=source_frame[source_frame.domain==domain]
        for reference in ['R_raw','R_normalized']:
            a=subset[subset.group==reference].set_index('source')
            b=subset[subset.group=='G'].set_index('source').loc[a.index]
            values={}
            for col in metrics:
                delta=(b[col]-a[col]).to_numpy()
                boot=np.median(delta[rng.integers(len(delta),size=(5000,len(delta)))],axis=1)
                values[col]={'real_median':float(a[col].median()),'generated_source_median':float(b[col].median()),
                    'paired_delta_median':float(np.median(delta)),
                    'paired_delta_ci95':[float(v) for v in np.percentile(boot,[2.5,97.5])]}
            results[domain+'__'+reference+'_vs_G']=values
    output={'status':'COMPLETE_POST_HOC_MORPHOLOGY_SENSITIVITY','n_sources':56,'test_val_images_read':0,
        'threshold_fraction':.01,'surface_units':'working-grid voxel units','metrics':results,
        'script_sha256':sha(Path(__file__)),
        'boundary':'Source nonzero domain is an evaluation sensitivity, not independent brain segmentation; no model or image intensities changed. Exploratory intervals, not preregistered confirmation.'}
    (args.out/'AGGREGATE.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print('SHAPE_CONTROL_COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--asset-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
