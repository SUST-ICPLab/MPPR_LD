"""Read-only portable integrity verification; does not require a GPU."""
from pathlib import Path
import csv,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest().upper()
def main():
 rows=list(csv.DictReader((ROOT/'SHA256SUMS.csv').open(encoding='utf-8')));fail=[]
 for r in rows:
  p=ROOT/r['path']
  if not p.is_file() or p.stat().st_size!=int(r['bytes']) or sha(p)!=r['sha256']:fail.append(r['path'])
 c=json.loads((ROOT/'exports/COMPLETE.json').read_text())
 assert c['sources']==56 and c['final_generated_volumes']==224 and c['new_random_samples']==0
 manifest=list(csv.DictReader((ROOT/'exports/IMAGE_MANIFEST.csv').open()))
 assert len(manifest)==560 and len(list((ROOT/'exports/references').glob('*/*.nii.gz')))==168
 for model in ['baseline','repair19']:
  assert len([r for r in manifest if r['model']==model and r['purpose']=='generated'])==224
  assert len([r for r in manifest if r['model']==model and r['purpose']=='paired'])==56
 if fail:raise RuntimeError('Integrity failures: '+str(fail))
 print(json.dumps({'status':'PASS','files_verified':len(rows),'final_generated_volumes':224,'baseline_generated_volumes':224,'paired_reconstructions':112,'reference_volumes':168,'all_hashes_match':True}))
if __name__=='__main__':main()
