"""Resume the registered second seed after a control-mapping class alias error.

Capture the historical intensity class before candidate.install mutates the
shared geometry module. Do not retrain control or change registered objectives.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import sys
sys.dont_write_bytecode=True
from repair_geometry_trial import GeometryAdapter as HistoricalIntensityAdapter
import repair_geometry_trial as geometry
import replicate_conditioned_residual as replication
from repair_decoder_trial import torch_read
from server_diagnosis import sha


def register(a):
    replication.check_registry(a)
    exit_record=json.loads(a.failed_exit.read_text())
    if exit_record['exit_code'] != 1: raise RuntimeError('Expected terminal failed mapping pipeline')
    source=a.control_trial/f'B3_boundary_seed{replication.SEED}'
    done=json.loads((source/'TRAIN_COMPLETE.json').read_text())
    ck=torch_read(source/'head.pt')
    if done['updates'] != 192 or done['head_sha256'] != sha(source/'head.pt') or ck['seed'] != replication.SEED:
        raise RuntimeError('Completed second-seed control required')
    for name in [f'B1_original_seed{replication.SEED}',f'B3_boundary_seed{replication.SEED}',f'evaluation_tune_seed{replication.SEED}']:
        if (a.trial/name).exists(): raise RuntimeError('Dependent work already exists; do not restart')
    replication.fresh_json(a.trial/'SECOND_SEED_RESUME_PROTOCOL.json',{
        'status':'REGISTERED_MAPPING_FIX_BEFORE_CANDIDATE_TRAINING',
        'replication_protocol_sha256':sha(a.trial/'SECOND_SEED_PROTOCOL.json'),
        'implementation_sha256':sha(Path(__file__)),
        'pipeline_sha256':sha(Path(__file__).parent.parent/'resume_conditioned_residual_replication.sh'),
        'original_failed_exit_sha256':sha(a.failed_exit),
        'completed_control_head_sha256':sha(source/'head.pt'),
        'completed_control_log_sha256':sha(source/'TRAIN_LOG.csv'),
        'original_replication_implementation_sha256':sha(Path(replication.__file__)),
        'historical_geometry_implementation_sha256':sha(Path(geometry.__file__)),
        'reason':'Candidate installation mutates geometry.GeometryAdapter to a transport model. The original mapping used that mutable attribute instead of capturing the historical intensity-only class.',
        'fix':'Capture the original class at import time; supply it only to the control-mapping routine. Original mapping arithmetic, 4fit x3 purpose/variant comparisons and native outputs unchanged.',
        'new_control_optimizer_updates':0,'candidate_not_yet_trained':True,
        'training_objectives_thresholds_and_budget_unchanged':True,'audit_access':False})


def check(a):
    replication.check_registry(a)
    reg=json.loads((a.trial/'SECOND_SEED_RESUME_PROTOCOL.json').read_text())
    source=a.control_trial/f'B3_boundary_seed{replication.SEED}'
    expected={'implementation_sha256':sha(Path(__file__)),
        'pipeline_sha256':sha(Path(__file__).parent.parent/'resume_conditioned_residual_replication.sh'),
        'replication_protocol_sha256':sha(a.trial/'SECOND_SEED_PROTOCOL.json'),
        'original_replication_implementation_sha256':sha(Path(replication.__file__)),
        'historical_geometry_implementation_sha256':sha(Path(geometry.__file__)),
        'completed_control_head_sha256':sha(source/'head.pt'),
        'completed_control_log_sha256':sha(source/'TRAIN_LOG.csv')}
    if any(reg[k]!=v for k,v in expected.items()): raise RuntimeError('Mapping resume provenance changed')


def map_control(a):
    check(a)
    # Local reference replacement only: leave the shared module and original
    # registered script untouched; its installer may continue mutating globals.
    original=replication.geometry
    replication.geometry=SimpleNamespace(install=geometry.install,GeometryAdapter=HistoricalIntensityAdapter)
    try:
        replication.map_control(a)
    finally:
        replication.geometry=original
    record=json.loads((a.trial/'SECOND_SEED_CONTROL_PARITY.json').read_text())
    if record['maxabs'] != 0: raise RuntimeError('Mapping is not exact')
    replication.fresh_json(a.trial/'SECOND_SEED_MAPPING_FIX_VERIFICATION.json',{
        'status':'PASS_CAPTURED_HISTORICAL_CONTROL_CLASS',
        'resume_protocol_sha256':sha(a.trial/'SECOND_SEED_RESUME_PROTOCOL.json'),
        'parity_sha256':sha(a.trial/'SECOND_SEED_CONTROL_PARITY.json'),
        'fit_sources':4,'purpose_variant_comparisons':12,'maxabs':0.,
        'control_retrained':False,'audit_access':False})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['register','map-control','check'])
    for name in ['asset-root','trial','control-trial']:
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--failed-exit',type=Path)
    args=parser.parse_args()
    {'register':register,'map-control':map_control,'check':check}[args.mode](args)
