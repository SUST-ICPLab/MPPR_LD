"""Original supplemental safety metrics using transport model and source normal."""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import check_conditional_safety as safety
import repair_transport_trial as transport
from server_diagnosis import sha,dump
from repair_decoder_trial import private_path

def run(a):
    transport.install(a.trial);safety.GeometryAdapter=transport.TransportAdapter;safety.signed_gate=transport.transport_gate
    path=a.trial/'SUPPLEMENTAL_SAFETY_PROTOCOL.json'
    if a.mode=='register':
        safety.register(a);reg=json.loads(path.read_text())
        reg.update(transport_safety_wrapper_sha256=sha(Path(__file__)),transport_implementation_sha256=sha(Path(transport.__file__)),primary_evaluation_may_already_be_running=False);dump(path,reg)
    else:
        reg=json.loads(path.read_text())
        if reg['transport_safety_wrapper_sha256']!=sha(Path(__file__)) or reg['transport_implementation_sha256']!=sha(Path(transport.__file__)):raise RuntimeError('Safety registration changed')
        safety.run(a)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','evaluate'])
    for name in ['asset-root','trial']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--out',type=Path);p.add_argument('--split',choices=['tune','audit'],default='tune');p.add_argument('--seed',type=int,default=20260920)
    a=p.parse_args();private_path(a.trial);run(a)
