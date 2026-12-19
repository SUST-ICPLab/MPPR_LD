"""Same-side normalized coarse generated loss; unchanged adapter and budget.

This is a loss-support ablation against repair06, not a new architecture or
additional training of its checkpoint. All evaluation operators stay frozen.
"""
import argparse
import copy
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
import sys
sys.dont_write_bytecode = True
import torch
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_decoder_trial import protocol, private_path, torch_read, roi_mean
from server_diagnosis import dump, sha

_original_generated_item = generated.generated_item


def same_side_structure(prediction, target, boundary, gate):
    editable = (gate != 0).to(prediction.dtype)
    region = boundary*editable; denominator = region.sum().clamp_min(1.)
    terms = []
    for kernel in (3, 5):
        term = prediction.sum()*0
        for side in (gate > 0, gate < 0):
            mask = side.to(prediction.dtype)
            mass = generated.local_average(mask, kernel).clamp_min(1e-8)
            error_average = generated.local_average((prediction-target)*mask, kernel)/mass
            term = term+(error_average.abs()*region*mask).sum()/denominator
        terms.append(term)
    return sum(terms)/2


def separated_losses(prediction, target, outer, boundary, gate):
    editable = (gate != 0).to(prediction.dtype)
    background = roi_mean(abs(prediction-target), outer*editable)
    return background, same_side_structure(prediction, target, boundary, gate)


def reused_generated_item(a, spec, source, records):
    parent = Path(spec['generated_cache_source_trial'])
    if sha(parent/'PROTOCOL.json') != spec['generated_cache_source_protocol_sha256']:
        raise RuntimeError('Source cache protocol changed')
    return _original_generated_item(SimpleNamespace(trial=parent), protocol(parent), source, records)


def install(trial):
    spec = protocol(trial)
    if sha(Path(__file__)) != spec['separated_implementation_sha256']:
        raise RuntimeError('Separated implementation changed')
    generated.verify_implementation(trial)
    generated.generated_losses = separated_losses
    generated.generated_item = reused_generated_item


def prepare(a):
    private_path(a.trial); old = generated.verify_implementation(a.previous_trial)
    if json.loads((a.previous_trial/'SELECTION.json').read_text())['selected'] is not None:
        raise RuntimeError('Previous trial not failed')
    a.trial.mkdir(exist_ok=False); spec = copy.deepcopy(old)
    source = a.previous_trial/'B3_boundary_seed20260920'
    spec.update(status='REGISTERED_BEFORE_SAME_SIDE_LOSS_TRAINING',
        separated_implementation_sha256=sha(Path(__file__)),
        arm_meaning={'B1_original': 'Mixed-neighborhood generated loss control; exact repair06 B3 tensors and logs',
                     'B3_boundary': 'Same architecture and loss weights, coarse mean uses editable same-side neighbors only'},
        rationale='Fit-only decomposition found about 35%/26% opposite-side editable gradient mass for inner/outer-centered coarse losses. Test isolation without claiming this proves causality.',
        loss={'paired_both': old['loss']['paired_both'],
              'generated_control': old['loss']['generated_candidate'],
              'generated_candidate': '1.0 editable outer L1 + 1.0 mean across widths 3/5 of same-side normalized local residual means in editable boundary. Same centre voxel weighting as control.',
              'texture_boundary': old['loss']['texture_boundary']},
        same_side_definition='Neighbors satisfy gate>0 or gate<0, excluding protected voxels; divide local masked residual mean by local mask mean. Loss centers retain original editable boundary weighting; no equal-side reweighting.',
        generated_cache_source_trial=str(a.previous_trial.resolve()),
        generated_cache_source_protocol_sha256=sha(a.previous_trial/'PROTOCOL.json'),
        previous_trial_protocol_sha256=sha(a.previous_trial/'PROTOCOL.json'),
        previous_trial_selection_sha256=sha(a.previous_trial/'SELECTION.json'),
        control_reuse={'source_trial_protocol_sha256': sha(a.previous_trial/'PROTOCOL.json'),
            'source_arm': 'B3_boundary', 'source_head_sha256': sha(source/'head.pt'), 'mapping': 'Exact adapter tensors'},
        budget_note='Both arms represent 192 updates, identical source and generated variant schedules. Candidate changes local averaging arithmetic, so optimizer budget is matched but exact FLOPs are not.',
        selection='All unchanged original and expanded gates; paired boundary L1 must beat repair06 control by 5%. Same adaptive tune split, no audit opening on failure.')
    dump(a.trial/'PROTOCOL.json', spec)
    cache = json.loads((a.previous_trial/'CACHE_COMPLETE.json').read_text()); cache['protocol_sha256'] = sha(a.trial/'PROTOCOL.json')
    dump(a.trial/'CACHE_COMPLETE.json', cache)
    gc = json.loads((a.previous_trial/'GENERATED_CACHE_COMPLETE.json').read_text())
    if gc['protocol_sha256'] != sha(a.previous_trial/'PROTOCOL.json'): raise RuntimeError('Generated cache source mismatch')
    gc.update(protocol_sha256=sha(a.trial/'PROTOCOL.json'), reused_source_manifest_sha256=sha(a.previous_trial/'GENERATED_CACHE_COMPLETE.json'))
    dump(a.trial/'GENERATED_CACHE_COMPLETE.json', gc)
    dest = a.trial/'B1_original_seed20260920'; dest.mkdir()
    ck = torch_read(source/'head.pt'); original = {k: v.clone() for k, v in ck['delta_state'].items()}
    if ck['protocol_sha256'] != sha(a.previous_trial/'PROTOCOL.json'): raise RuntimeError('Control checkpoint mismatch')
    ck.update(protocol_sha256=sha(a.trial/'PROTOCOL.json'), arm='B1_original', source_checkpoint_sha256=sha(source/'head.pt'))
    torch.save(ck, dest/'head.pt')
    if any(not torch.equal(v, torch_read(dest/'head.pt')['delta_state'][k]) for k, v in original.items()): raise RuntimeError('Control mapping changed')
    shutil.copyfile(source/'TRAIN_LOG.csv', dest/'TRAIN_LOG.csv')
    done = json.loads((source/'TRAIN_COMPLETE.json').read_text())
    done.update(head_sha256=sha(dest/'head.pt'), reused_control=True, new_optimizer_updates=0,
        source_arm='B3_boundary', source_checkpoint_sha256=sha(source/'head.pt'), control_tensors_exact=True)
    dump(dest/'TRAIN_COMPLETE.json', done)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'smoke', 'train', 'evaluate', 'select'])
    for name in ['asset-root', 'trial']: parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--previous-trial', type=Path)
    parser.add_argument('--arm', choices=shared.ARMS, default='B3_boundary')
    parser.add_argument('--seed', type=int, default=20260920); parser.add_argument('--split', choices=['tune', 'audit'], default='tune')
    a = parser.parse_args(); private_path(a.trial)
    if a.mode == 'prepare': prepare(a)
    else:
        install(a.trial)
        if a.mode in ['smoke', 'train']: getattr(generated, a.mode)(a)
        else: getattr(shared, a.mode)(a)
