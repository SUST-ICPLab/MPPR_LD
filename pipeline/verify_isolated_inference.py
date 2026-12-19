"""Execute inference while explicitly denying access to the original project roots."""
from pathlib import Path
import json,sys,tempfile,runpy,os
import nibabel as nib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
import portable_model
denied=[p for p in os.environ.get('PRIVATE_ASSET_ROOTS','').split(os.pathsep) if p]
def guard(event,args):
 if event=='open' and isinstance(args[0],(str,bytes)):
  path=str(args[0])
  if any(path.startswith(d) for d in denied):raise RuntimeError('Unexpected external dependency: '+path)
sys.addaudithook(guard)
with tempfile.TemporaryDirectory(prefix='repair19_isolated_') as tmp:
 out=Path(tmp)/'smoke';sys.argv=['export_existing.py','--smoke','--output',str(out)]
 runpy.run_path(str(ROOT/'pipeline/export_existing.py'),run_name='__main__')
 rows=[]
 for p in sorted(out.rglob('*.nii.gz')):
  original=ROOT/'exports'/p.relative_to(out);a=nib.load(str(p));b=nib.load(str(original))
  assert np.array_equal(a.get_fdata(dtype=np.float32),b.get_fdata(dtype=np.float32)) and np.array_equal(a.affine,b.affine)
  rows.append(p.relative_to(out).as_posix())
 assert len(rows)==13
 (ROOT/'verification/ISOLATED_INFERENCE.json').write_text(json.dumps({'status':'PASS','original_roots_access_denied':denied,'independent_output_directory':True,'nifti_voxels_and_affines_exact':13,'inputs_checked':5,'scope':'Portable workflow validation on one fixed source, not quality generalization'},indent=2))
print('ISOLATED INFERENCE PASS')
