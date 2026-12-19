"""Read-only scientific checks, exact existing-image evidence and final manifests."""
from pathlib import Path
import json,csv,hashlib,sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from portable_model import ROOT
from structure_repair_inference import condition_geometry
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest().upper()
mapping=json.loads((ROOT/'inputs/CASE_MAPPING_PRIVATE.json').read_text());g=torch.load(ROOT/'inputs/existing_synthetic_latents.pt',map_location='cpu',weights_only=False)
torch.set_num_threads(4)
for m in mapping:
 z=np.load(ROOT/m['condition_path']);s=torch.from_numpy(z['raw_source_support']).float()[None,None]
 assert torch.equal(torch.nn.functional.avg_pool3d(s,2)[0,0],g['conditions_64'][m['generated_index'],2])
 assert m['historical_split']=='train'
complete=json.loads((ROOT/'exports/COMPLETE.json').read_text());assert complete['sources']==56 and complete['final_generated_volumes']==224
div=list(csv.DictReader((ROOT/'exports/DIVERSITY_CASES.csv').open()))
for scope,file in [('tune','SUPPLEMENTAL_SAFETY.json'),('audit','AUDIT_SUPPLEMENTAL_SAFETY_SEED20260920.json')]:
 target=json.loads((ROOT/'evidence/repair19'/file).read_text());rows=[r for r in div if r['adaptation_split']==scope];assert len(rows)==12
 for field,key in [('whole_ratio','whole_volume_diversity_ratio'),('band_ratio','editable_band_diversity_ratio_descriptive')]:
  assert abs(np.median([float(r[field]) for r in rows])-target[key]['median'])<1e-7
manifest=list(csv.DictReader((ROOT/'exports/IMAGE_MANIFEST.csv').open()));assert len(manifest)==560
for r in manifest:assert sha(ROOT/'exports'/r['path'])==r['sha256']
report={'status':'PASS','sources':56,'final_generated_volumes':224,'baseline_generated_volumes':224,'paired_reconstructions':112,'reference_volumes':168,'export_manifest_hashes_match':True,'all_source_supports_match_frozen_generator_conditions':True,'tune_and_audit_diversity_match_accepted_records':True,'new_random_samples':0,'locked_test_used':False,'scope':'Internal source-assisted engineering and package correctness, not clinical validation'}
(ROOT/'verification/FINAL_SCIENTIFIC_CHECKS.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
