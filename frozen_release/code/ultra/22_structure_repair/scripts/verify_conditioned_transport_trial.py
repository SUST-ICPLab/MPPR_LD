"""Verify fixed training coordinates and native fold, then all original gates."""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import torch
import repair_conditioned_transport_trial as conditioned
import verify_branch_transport_trial as original
from repair_decoder_trial import protocol, torch_read
from server_diagnosis import dump, sha


def run(a):
    conditioned.install(a.trial); spec = protocol(a.trial)
    smoke = json.loads((a.trial/'CONDITIONED_SMOKE.json').read_text())
    if (smoke['protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or smoke['status'] != 'PASS_ZERO_CONDITIONED_COORDINATES'
            or smoke['native_fold_maxabs'] != 0 or smoke['optimized_parameters'] != 3380
            or smoke['fixed_buffer_elements'] != 2*676*676 or smoke['implementation_hashes'] != conditioned.implementation_hashes()):
        raise RuntimeError('Conditioned smoke incomplete')
    run = a.trial/f'B3_boundary_seed{a.seed}'; done = json.loads((run/'TRAIN_COMPLETE.json').read_text())
    if (done['conditioned_implementation_hashes'] != conditioned.implementation_hashes()
            or done['input_transforms_sha256'] != spec['input_transforms_sha256']
            or done['training_coordinates_sha256'] != sha(run/'TRAINING_COORDINATES_PRIVATE.pt')
            or not done['fixed_input_transforms_unchanged'] or not done['all_zero_initialization']
            or done['native_fold_maxabs'] != 0 or done['native_fold_fit_sources'] != 4
            or done['native_fold_purposes_and_variants'] != ['paired', 'generated0', 'generated1']):
        raise RuntimeError('Coordinate training provenance incomplete')
    native = torch_read(run/'head.pt')['delta_state']; coordinate_payload = torch_read(run/'TRAINING_COORDINATES_PRIVATE.pt')
    if coordinate_payload['protocol_sha256'] != sha(a.trial/'PROTOCOL.json'): raise RuntimeError('Coordinate identity changed')
    state = coordinate_payload['delta_state']; transforms = conditioned.transforms(a.trial)
    expected = {'intensity.weight', 'intensity.bias', 'outer_transport.weight', 'outer_transport.bias'}
    expected |= {'inner_transport.'+p+'.'+k for p in conditioned.branch.PURPOSES for k in ['theta', 'transform']}
    if set(state) != expected or not all(torch.isfinite(v).all() for v in state.values()): raise RuntimeError('Coordinate schema invalid')
    for purpose in conditioned.branch.PURPOSES:
        prefix = 'inner_transport.'+purpose+'.'; matrix = state[prefix+'transform']; theta = state[prefix+'theta']
        if matrix.dtype != torch.float64 or matrix.shape != (676, 676) or theta.shape != (676,) or not torch.equal(matrix, transforms[purpose]):
            raise RuntimeError('Fixed matrix/coordinate contract changed')
        beta = (matrix.cuda()@theta.cuda().double()).float().cpu()
        if not torch.equal(beta[:-1].reshape(1, 25, 3, 3, 3), native[prefix+'weight']) or not torch.equal(beta[-1:], native[prefix+'bias']):
            raise RuntimeError('Saved native fold not exactly reproduced')
    if any(not torch.equal(native[key], state[key]) for key in native if not key.startswith('inner_transport.')):
        raise RuntimeError('Other heads changed during fold')
    original.run(a)
    result = json.loads(a.out.read_text())
    result.update(fixed_input_coordinates_verified=True, native_fold_recomputed_exact=True,
                  conditioned_implementation_hashes=conditioned.implementation_hashes(),
                  input_transforms_sha256=spec['input_transforms_sha256'],
                  training_coordinates_sha256=done['training_coordinates_sha256'])
    dump(a.out, result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--trial', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--split', choices=['tune', 'audit'], required=True)
    p.add_argument('--seed', type=int, required=True); run(p.parse_args())
