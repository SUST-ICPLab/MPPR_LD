"""Unchanged supplemental metrics, with a registered nonlinear model factory."""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import check_conditional_safety as safety
import repair_nonlinear_trial as nonlinear
from server_diagnosis import sha,dump
from repair_decoder_trial import private_path


def run(a):
    nonlinear.install(a.trial)
    safety.GeometryAdapter=nonlinear.NonlinearAdapter
    path=a.trial/'SUPPLEMENTAL_SAFETY_PROTOCOL.json'
    if a.mode=='register':
        safety.register(a)
        reg=json.loads(path.read_text())
        reg.update(nonlinear_safety_wrapper_sha256=sha(Path(__file__)),
                   nonlinear_implementation_sha256=sha(Path(nonlinear.__file__)),
                   primary_evaluation_may_already_be_running=False)
        dump(path,reg)
    else:
        reg=json.loads(path.read_text())
        if reg['nonlinear_safety_wrapper_sha256']!=sha(Path(__file__)) or reg['nonlinear_implementation_sha256']!=sha(Path(nonlinear.__file__)):
            raise RuntimeError('Nonlinear safety registration changed')
        safety.run(a)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['register','evaluate'])
    for name in ['asset-root','trial']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--out',type=Path);p.add_argument('--split',choices=['tune','audit'],default='tune')
    p.add_argument('--seed',type=int,default=20260920);a=p.parse_args();private_path(a.trial);run(a)
