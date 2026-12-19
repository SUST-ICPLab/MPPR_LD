"""Restore exact server NIfTI bytes from verified transfer representation."""
from pathlib import Path
import json,hashlib,gzip,argparse
import numpy as np
import nibabel as nib
def sha(b):return hashlib.sha256(b).hexdigest().upper()
a=argparse.ArgumentParser();a.add_argument('--transport',type=Path,required=True);a.add_argument('--bundle',type=Path,required=True);a.add_argument('--old-images',type=Path,required=True);args=a.parse_args()
import os
if os.name=='nt':args.old_images=Path('\\\\?\\'+str(args.old_images.resolve()))
for p in sorted(args.transport.glob('C*.npz')):
 z=np.load(p);records=json.loads(str(z['records']));case=p.stem;condition=np.load(args.bundle/f'inputs/conditions/{case}.npz');arrays={}
 for r in records:
  key=r['key'];name=r['sample'];method=r['method']
  if method=='full':arr=z[key+'_array']
  elif method=='local_existing':
   branch,v=name.rsplit('_v',1);folder='lesion_conditioned' if branch=='lesion' else 'lesion_null';f=args.old_images/folder/f'step20_{folder}_{r["source"]}_v{v}.nii.gz';arr=nib.load(str(f)).get_fdata(dtype=np.float32)
   assert sha(arr.tobytes())==str(z[key+'_old_voxel_sha'])
  elif method=='sparse_exact_values':
   arr=arrays['baseline_'+name].copy();flat=arr.ravel().copy();flat[z[key+'_index']]=z[key+'_values'];arr=flat.reshape(arr.shape)
  elif method=='condition_cache':arr={'real_normalized':condition['target'][0].astype(np.float32),'protected_lesion':condition['lesion'][0].astype(np.float32),'source_support':condition['raw_source_support'].astype(np.float32)}[name]
  else:raise ValueError(method)
  arrays[key]=arr;raw=z[key+'_header'].tobytes()+arr.astype('<f4').tobytes(order='F');encoded=z[key+'_gzip_header'].tobytes()+gzip.compress(raw,compresslevel=1,mtime=0)[10:]
  assert sha(encoded)==r['sha256'],r['relative_path']
  dest=args.bundle/r['relative_path'];dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(encoded)
 print('RESTORED',case,flush=True)

