"""Verify fixed training coordinates and native fold, then all original gates."""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import torch
import repair_direct_intensity_trial as conditioned
import verify_gated_trial as original
from repair_decoder_trial import protocol, torch_read
from server_diagnosis import dump, sha


def verify_routing(a):
    conditioned.install(a.trial); spec = protocol(a.trial)
    smoke = json.loads((a.trial/'ROUTING_SMOKE.json').read_text())
    if (smoke['status'] != 'PASS_EXPLICIT_PURPOSE_ROUTING' or smoke['protocol_sha256'] != sha(a.trial/'PROTOCOL.json')
            or smoke['optimizer_updates'] != 0 or smoke['both_purpose_control_maxabs'] != 0
            or len(smoke['cases']) != 8 or [r['purpose'] for r in smoke['cases']] != ['paired', 'generated']*4
            or not all(r['unused_heads_disconnected'] and r['initial_identity_exact'] for r in smoke['cases'])):
        raise RuntimeError('Routing smoke incomplete')
    evaluation = json.loads((a.trial/f'evaluation_{a.split}_seed{a.seed}/COMPLETE.json').read_text())
    expected = {'paired': 'paired', 'lesion': 'generated', 'null': 'generated', 'variants': [0, 1]}
    if (evaluation['routing'] != expected or not evaluation['cumulative_cap_pass']
            or evaluation['implementation_sha256'] != spec['direct_intensity_implementation_hashes']['evaluate_direct_intensity.py']
            or evaluation['protocol_sha256'] != sha(a.trial/'PROTOCOL.json')):
        raise RuntimeError('Evaluation routing/scope changed')
    for arm in ['B1_original', 'B3_boundary']:
        ck = torch_read(a.trial/f'{arm}_seed{a.seed}/head.pt')
        done = json.loads((a.trial/f'{arm}_seed{a.seed}/TRAIN_COMPLETE.json').read_text())
        state = ck['delta_state']
        keys = {'outer_transport.weight', 'outer_transport.bias'} | {'intensity.'+group+'.'+key for group in ['inner.paired', 'inner.generated', 'outer'] for key in ['weight', 'bias']}
        keys |= {'inner_transport.'+p+'.'+s for p in conditioned.PURPOSES for s in ['weight', 'bias']}
        if set(state) != keys or sum(x.numel() for x in state.values()) != conditioned.PARAMETERS:
            raise RuntimeError('Branch checkpoint architecture differs')
        if arm == 'B1_original':
            if any(torch.count_nonzero(v) for k, v in state.items() if not k.startswith('intensity.')):
                raise RuntimeError('Control transport changed')
            for suffix in ['weight', 'bias']:
                if not torch.equal(state['intensity.inner.paired.'+suffix], state['intensity.inner.generated.'+suffix]): raise RuntimeError('Control purposes differ')
        elif done['direct_intensity_implementation_hashes'] != spec['direct_intensity_implementation_hashes']:
            raise RuntimeError('Branch training provenance missing')
    residual = json.loads((a.trial/'DIRECT_INTENSITY_SMOKE.json').read_text())['intensity_checks']
    if len(residual) != 8 or [r['purpose'] for r in residual] != ['paired', 'generated']*4:
        raise RuntimeError('Residual smoke scope mismatch')
    if not all(all(r[k] for k in ['outer_protected_exact', 'opposite_purpose_exact', 'gradient_routing_pass']) for r in residual):
        raise RuntimeError('Residual routing/isolation failed')


def run(a):
    conditioned.install(a.trial); spec = protocol(a.trial)
    smoke = json.loads((a.trial/'DIRECT_INTENSITY_SMOKE.json').read_text())
    if (smoke['protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or smoke['status'] != 'PASS_ZERO_DIRECT_INTENSITY_COORDINATES'
            or smoke['native_fold_maxabs'] != 0 or smoke['optimized_parameters'] != 4056
            or smoke['prior_nonzero_mapping_maxabs'] > spec['prior_nonzero_mapping_tolerance']
            or smoke['fixed_buffer_elements'] != 2*676*676 or smoke['implementation_hashes'] != conditioned.implementation_hashes()):
        raise RuntimeError('Conditioned smoke incomplete')
    run = a.trial/f'B3_boundary_seed{a.seed}'; done = json.loads((run/'TRAIN_COMPLETE.json').read_text())
    if (done['direct_intensity_implementation_hashes'] != conditioned.implementation_hashes()
            or done['input_transforms_sha256'] != spec['input_transforms_sha256']
            or done['training_coordinates_sha256'] != sha(run/'TRAINING_COORDINATES_PRIVATE.pt')
            or not done['fixed_input_transforms_unchanged'] or not done['all_zero_initialization']
            or done['native_fold_maxabs'] != 0 or done['native_fold_fit_sources'] != 4
            or done['native_fold_purposes_and_variants'] != ['paired', 'generated0', 'generated1']):
        raise RuntimeError('Coordinate training provenance incomplete')
    native = torch_read(run/'head.pt')['delta_state']; coordinate_payload = torch_read(run/'TRAINING_COORDINATES_PRIVATE.pt')
    if coordinate_payload['protocol_sha256'] != sha(a.trial/'PROTOCOL.json'): raise RuntimeError('Coordinate identity changed')
    state = coordinate_payload['delta_state']; transforms = conditioned.transforms(a.trial)
    expected = {'outer_transport.weight', 'outer_transport.bias'} | {'intensity.'+group+'.'+key for group in ['inner.paired', 'inner.generated', 'outer'] for key in ['weight', 'bias']}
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
    verify_routing(a)
    original.run(a)
    result = json.loads(a.out.read_text())
    result.update(fixed_input_coordinates_verified=True, native_fold_recomputed_exact=True,
                  direct_intensity_implementation_hashes=conditioned.implementation_hashes(),
                  explicit_purpose_routing_verified=True, direct_inner_intensity_exclusion_verified=True,
                  both_purpose_control_parity_exact=True, cumulative_cap_verified=True,
                  input_transforms_sha256=spec['input_transforms_sha256'],
                  training_coordinates_sha256=done['training_coordinates_sha256'])
    dump(a.out, result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--trial', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--split', choices=['tune', 'audit'], required=True)
    p.add_argument('--seed', type=int, required=True); run(p.parse_args())
