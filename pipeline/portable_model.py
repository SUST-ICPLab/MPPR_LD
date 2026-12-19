"""Relocatable loader. Original acceptance remains unchanged as provenance."""
from pathlib import Path
import json,sys,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'frozen_release/code/ultra/22_structure_repair/scripts'))
import torch
from server_diagnosis import sha,load_autoencoder
from repair_decoder_trial import setup,torch_read
from structure_repair_inference import StructureRepairDecoder
def load():
 c=json.loads((ROOT/'BUNDLE_CONTRACT.json').read_text())
 a=json.loads((ROOT/'evidence/ENGINEERING_ACCEPTANCE_ORIGINAL.json').read_text())
 assert sha(ROOT/'evidence/ENGINEERING_ACCEPTANCE_ORIGINAL.json')==c['acceptance_sha256']
 assert a['primary_seed']==20260920 and a['all_quality_gates_pass'] and a['real_inference_integration_exact']
 assert set(c['evidence_map'])==set(a['required_evidence_sha256'])
 for original,item in c['evidence_map'].items():
  assert item['sha256']==a['required_evidence_sha256'][original] and sha(ROOT/item['path'])==item['sha256']
 for role,item in c['models'].items():assert sha(ROOT/item['path'])==item['sha256']
 for role in ['autoencoder','repair_head']:assert c['models'][role]['sha256']==a['model_files'][role]['sha256']
 setup();ae=load_autoencoder(ROOT/c['models']['autoencoder']['path'],torch.device('cuda'))
 ck=torch_read(ROOT/c['models']['repair_head']['path'])
 assert ck['seed']==20260920 and ck['protocol_sha256']==c['trial_protocol_sha256']
 assert json.loads((ROOT/'inputs/NORMALIZATION.json').read_text())==a['parent_normalization']
 return StructureRepairDecoder(ae,ck['delta_state']),a['parent_normalization']
