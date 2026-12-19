"""Same-side spatial-moment loss ablation against repair07, fixed budget."""
import argparse
import copy
import json
import shutil
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import torch
import repair_generated_trial as generated
import repair_separated_trial as separated
import repair_gated_trial as shared
import diagnose_spatial_moments as moments
from repair_decoder_trial import protocol, private_path, torch_read
from server_diagnosis import dump, sha


def moment_losses(prediction, target, outer, boundary, gate):
    background, structure = separated.separated_losses(prediction, target, outer, boundary, gate)
    return background, structure+moments.same_side_moments(prediction, target, boundary, gate)


def install(trial):
    spec = protocol(trial)
    if spec['moment_implementation_sha256'] != sha(Path(__file__)) or spec['moment_operator_sha256'] != sha(Path(moments.__file__)):
        raise RuntimeError('Moment implementation changed')
    separated.install(trial)
    generated.generated_losses = moment_losses


def prepare(a):
    private_path(a.trial); separated.install(a.previous_trial); old = protocol(a.previous_trial)
    if 'nonlinear_implementation_sha256' in old: raise RuntimeError('Control must be repair07 linear model')
    if json.loads((a.previous_trial/'SELECTION.json').read_text())['selected'] is not None:
        raise RuntimeError('Previous trial not failed')
    evidence = json.loads(a.diagnostic.read_text())
    if evidence['status'] != 'FIT_ONLY_SPATIAL_MOMENT_ORACLE_DIAGNOSTIC' or evidence['n_fit_sources'] != 8:
        raise RuntimeError('Diagnostic evidence missing')
    a.trial.mkdir(exist_ok=False); spec = copy.deepcopy(old)
    source = a.previous_trial/'B3_boundary_seed20260920'
    spec.update(status='REGISTERED_BEFORE_GENERATED_SPATIAL_MOMENT_TRAINING',
        moment_implementation_sha256=sha(Path(__file__)), moment_operator_sha256=sha(Path(moments.__file__)),
        diagnostic_result_sha256=sha(a.diagnostic),
        arm_meaning={'B1_original': 'Exact repair07 linear model with same-side mean loss',
                     'B3_boundary': 'Same linear model and targets plus 1.0 generated same-side centered first residual moments'},
        loss={'paired_both': old['loss']['paired_both'], 'generated_control': old['loss']['generated_candidate'],
              'generated_candidate': '1.0 editable outer L1 + 1.0 same-side mean residual L1 + 1.0 same-side centered first residual moment L1; widths 3/5 and three axes averaged equally',
              'texture_boundary': 'Generated spatial moment targets use source intensities only in the existing editable boundary. No generated whole-image, lesion or protected interior texture regression.'},
        rationale='Fixed fit image-space diagnostic found a small improvement in ASD and boundary L1 when adding centered first moments; this oracle evidence is weak and does not establish predictor learnability. Test one fixed ablation.',
        previous_trial_protocol_sha256=sha(a.previous_trial/'PROTOCOL.json'),
        previous_trial_selection_sha256=sha(a.previous_trial/'SELECTION.json'),
        control_reuse={'source_trial':str(a.previous_trial.resolve()), 'source_trial_protocol_sha256':sha(a.previous_trial/'PROTOCOL.json'),
            'source_arm':'B3_boundary', 'source_head_sha256':sha(source/'head.pt'), 'mapping':'Exact 1352 adapter parameters'},
        budget_note='Both arms represent 192 optimizer updates with identical architecture, initialization, source and generated variant order. Candidate adds loss computation; not FLOP matched.',
        selection='All original and expanded gates unchanged. Must beat repair07 paired boundary L1 by at least 5%; no audit or second seed unless passed.')
    dump(a.trial/'PROTOCOL.json', spec)
    for name in ['CACHE_COMPLETE.json', 'GENERATED_CACHE_COMPLETE.json']:
        record = json.loads((a.previous_trial/name).read_text())
        if record['protocol_sha256'] != sha(a.previous_trial/'PROTOCOL.json'): raise RuntimeError('Cache identity changed')
        record['protocol_sha256'] = sha(a.trial/'PROTOCOL.json'); dump(a.trial/name, record)
    dest = a.trial/'B1_original_seed20260920'; dest.mkdir()
    ck = torch_read(source/'head.pt')
    if ck['protocol_sha256'] != sha(a.previous_trial/'PROTOCOL.json'): raise RuntimeError('Control provenance mismatch')
    original = {k:v.clone() for k,v in ck['delta_state'].items()}
    ck.update(arm='B1_original', protocol_sha256=sha(a.trial/'PROTOCOL.json'), source_checkpoint_sha256=sha(source/'head.pt'))
    torch.save(ck, dest/'head.pt')
    if any(not torch.equal(v, torch_read(dest/'head.pt')['delta_state'][k]) for k,v in original.items()):
        raise RuntimeError('Control tensors changed')
    shutil.copyfile(source/'TRAIN_LOG.csv', dest/'TRAIN_LOG.csv')
    done = json.loads((source/'TRAIN_COMPLETE.json').read_text())
    done.update(head_sha256=sha(dest/'head.pt'), reused_control=True, new_optimizer_updates=0,
                source_checkpoint_sha256=sha(source/'head.pt'), control_tensors_exact=True)
    dump(dest/'TRAIN_COMPLETE.json', done)


def train(a):
    if a.arm != 'B3_boundary': raise RuntimeError('Reuse registered control; generic B1 training is paired-only')
    install(a.trial); generated.train(a)
    path = a.trial/f'{a.arm}_seed{a.seed}'/'TRAIN_COMPLETE.json'
    done = json.loads(path.read_text()); done['moment_implementation_sha256'] = sha(Path(__file__)); dump(path, done)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['prepare', 'smoke', 'train', 'evaluate', 'select'])
    for name in ['asset-root', 'trial']: p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--previous-trial', type=Path); p.add_argument('--diagnostic', type=Path)
    p.add_argument('--arm', choices=shared.ARMS, default='B3_boundary'); p.add_argument('--seed', type=int, default=20260920)
    p.add_argument('--split', choices=['tune', 'audit'], default='tune'); a = p.parse_args(); private_path(a.trial)
    if a.mode in ['prepare', 'train']: globals()[a.mode](a)
    else:
        install(a.trial)
        if a.mode == 'smoke': generated.smoke(a)
        else: getattr(shared, a.mode)(a)
