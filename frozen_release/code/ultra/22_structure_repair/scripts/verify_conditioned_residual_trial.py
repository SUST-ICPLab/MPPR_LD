"""Verify fixed training coordinates and native fold, then all original gates."""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import torch
import repair_conditioned_residual_trial as conditioned
import pandas as pd
import numpy as np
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
            or evaluation['implementation_sha256'] != spec['residual_implementation_hashes']['evaluate_conditioned_residual.py']
            or evaluation['protocol_sha256'] != sha(a.trial/'PROTOCOL.json')):
        raise RuntimeError('Evaluation routing/scope changed')
    for arm in ['B1_original', 'B3_boundary']:
        ck = torch_read(a.trial/f'{arm}_seed{a.seed}/head.pt')
        done = json.loads((a.trial/f'{arm}_seed{a.seed}/TRAIN_COMPLETE.json').read_text())
        state = ck['delta_state']
        keys = {'intensity.weight', 'intensity.bias', 'outer_transport.weight', 'outer_transport.bias', 'paired_intensity.weight', 'paired_intensity.bias'}
        keys |= {'inner_transport.'+p+'.'+s for p in conditioned.PURPOSES for s in ['weight', 'bias']}
        if set(state) != keys or sum(x.numel() for x in state.values()) != conditioned.PARAMETERS:
            raise RuntimeError('Branch checkpoint architecture differs')
        if arm == 'B1_original':
            if any(torch.count_nonzero(v) for k, v in state.items() if not k.startswith('intensity.')):
                raise RuntimeError('Control transport changed')
        elif done['paired_intensity_implementation_hashes'] != spec['paired_intensity_implementation_hashes']:
            raise RuntimeError('Branch training provenance missing')
    residual = json.loads((a.trial/'PAIRED_INTENSITY_SMOKE.json').read_text())['residual_checks']
    if len(residual) != 8 or [r['purpose'] for r in residual] != ['paired', 'generated']*4:
        raise RuntimeError('Residual smoke scope mismatch')
    if not all(all(r[k] for k in ['prior_nonzero_mapping_exact', 'outer_protected_exact', 'generated_exclusion_exact', 'gradient_routing_pass']) for r in residual):
        raise RuntimeError('Residual routing/isolation failed')



def verify_isolation(a, spec, done):
    if done['isolation_implementation_hashes'] != conditioned.parent.implementation_hashes():
        raise RuntimeError('Inherited isolation implementation identity differs')
    if done['residual_implementation_hashes'] != conditioned.implementation_hashes():
        raise RuntimeError('Isolation training identity differs')
    if (not done['own_core_gradient_exclusion_exact_all_steps'] or not done['separate_block_clipping_verified']
            or not done['additional_paired_objective'] or done['historical13_bitwise_replay_claimed']
            or done['core_parameters'] != 3380 or done['residual_parameters'] != 676):
        raise RuntimeError('Changed training contract not recorded')
    smoke = json.loads((a.trial/'ISOLATION_SMOKE.json').read_text())
    if (smoke['protocol_sha256'] != sha(a.trial/'PROTOCOL.json')
            or smoke['implementation_hashes'] != conditioned.implementation_hashes()
            or smoke['status'] != 'PASS_ISOLATED_ACTUAL_PAIRED_OBJECTIVE'
            or smoke['fit_sources'] != 4 or smoke['optimizer_updates'] != 0 or len(smoke['checks']) != 4
            or not all(all(row.values()) for row in smoke['checks'])):
        raise RuntimeError('Actual paired isolation smoke failed')
    for name,key in [('PROTOCOL.json','shadow_protocol_sha256'),('RESULT.json','shadow_result_sha256')]:
        if sha(a.trial/('ISOLATION_SHADOW_'+name)) != spec[key]: raise RuntimeError('Shadow record changed')
    if done['residual_transform_sha256'] != spec['residual_transform_sha256']: raise RuntimeError('Residual transform provenance changed')
    frame = pd.read_csv(a.trial/f'B3_boundary_seed{a.seed}/TRAIN_LOG.csv')
    columns = ['core_total','residual_total','grad_norm','residual_grad_norm',
               'core_postclip_norm','residual_postclip_norm','core_gradient_exclusion_maxabs']
    if len(frame) != 192 or not np.isfinite(frame[columns].to_numpy()).all(): raise RuntimeError('Isolation log incomplete')
    if not frame.core_gradient_exclusion_maxabs.eq(0).all(): raise RuntimeError('Dedicated gradient affected core')
    if (frame[['grad_norm','residual_grad_norm']] <= 0).any().any(): raise RuntimeError('Disconnected block')
    post = frame[['core_postclip_norm','residual_postclip_norm']].to_numpy()
    if (post < 0).any() or (post > 1+1e-6).any() or (np.sqrt((post**2).sum(1)) > np.sqrt(2)+1e-6).any():
        raise RuntimeError('Separate clipping contract violated')
    if not np.allclose(frame.total, frame.core_total+frame.residual_total, rtol=2e-6, atol=1e-7):
        raise RuntimeError('Objective accounting inconsistent')


def run(a):
    conditioned.install(a.trial); spec = protocol(a.trial)
    smoke = json.loads((a.trial/'PAIRED_INTENSITY_SMOKE.json').read_text())
    if (smoke['protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or smoke['status'] != 'PASS_ZERO_PAIRED_INTENSITY_COORDINATES'
            or smoke['native_fold_maxabs'] != 0 or smoke['optimized_parameters'] != 4056
            or smoke['fixed_buffer_elements'] != 2*676*676 or smoke['implementation_hashes'] != conditioned.native_arch.implementation_hashes()):
        raise RuntimeError('Conditioned smoke incomplete')
    run = a.trial/f'B3_boundary_seed{a.seed}'; done = json.loads((run/'TRAIN_COMPLETE.json').read_text())
    if (done['paired_intensity_implementation_hashes'] != conditioned.native_arch.implementation_hashes()
            or done['input_transforms_sha256'] != spec['input_transforms_sha256']
            or done['training_coordinates_sha256'] != sha(run/'TRAINING_COORDINATES_PRIVATE.pt')
            or not done['fixed_input_transforms_unchanged'] or not done['all_zero_initialization']
            or done['native_fold_maxabs'] != 0 or done['native_fold_fit_sources'] != 4
            or done['native_fold_purposes_and_variants'] != ['paired', 'generated0', 'generated1']):
        raise RuntimeError('Coordinate training provenance incomplete')
    native = torch_read(run/'head.pt')['delta_state']; coordinate_payload = torch_read(run/'TRAINING_COORDINATES_PRIVATE.pt')
    if coordinate_payload['protocol_sha256'] != sha(a.trial/'PROTOCOL.json'): raise RuntimeError('Coordinate identity changed')
    state = coordinate_payload['delta_state']; transforms = conditioned.transforms(a.trial)
    expected = {'intensity.weight', 'intensity.bias', 'outer_transport.weight', 'outer_transport.bias', 'paired_intensity.theta', 'paired_intensity.transform'}
    expected |= {'inner_transport.'+p+'.'+k for p in conditioned.branch.PURPOSES for k in ['theta', 'transform']}
    if set(state) != expected or not all(torch.isfinite(v).all() for v in state.values()): raise RuntimeError('Coordinate schema invalid')
    for purpose in conditioned.branch.PURPOSES:
        prefix = 'inner_transport.'+purpose+'.'; matrix = state[prefix+'transform']; theta = state[prefix+'theta']
        if matrix.dtype != torch.float64 or matrix.shape != (676, 676) or theta.shape != (676,) or not torch.equal(matrix, transforms[purpose]):
            raise RuntimeError('Fixed matrix/coordinate contract changed')
        beta = (matrix.cuda()@theta.cuda().double()).float().cpu()
        if not torch.equal(beta[:-1].reshape(1, 25, 3, 3, 3), native[prefix+'weight']) or not torch.equal(beta[-1:], native[prefix+'bias']):
            raise RuntimeError('Saved native fold not exactly reproduced')
    matrix=state['paired_intensity.transform'];theta=state['paired_intensity.theta']
    if matrix.dtype!=torch.float64 or matrix.shape!=(676,676) or theta.shape!=(676,) or not torch.equal(matrix,transforms['paired_residual']):
        raise RuntimeError('Residual coordinate contract changed')
    beta=(matrix.cuda()@theta.cuda().double()).float().cpu()
    if not torch.equal(beta[:-1].reshape(1,25,3,3,3),native['paired_intensity.weight']) or not torch.equal(beta[-1:],native['paired_intensity.bias']):
        raise RuntimeError('Residual native fold differs')
    if any(not torch.equal(native[key], state[key]) for key in native if not key.startswith(('inner_transport.','paired_intensity.'))):
        raise RuntimeError('Other heads changed during fold')
    verify_routing(a)
    verify_isolation(a, spec, done)
    original.run(a)
    result = json.loads(a.out.read_text())
    result.update(fixed_input_coordinates_verified=True, native_fold_recomputed_exact=True,
                  paired_intensity_implementation_hashes=conditioned.native_arch.implementation_hashes(),
                  explicit_purpose_routing_verified=True, paired_intensity_exclusion_verified=True,
                  both_purpose_control_parity_exact=True, cumulative_cap_verified=True,
                  input_transforms_sha256=spec['input_transforms_sha256'],
                  training_coordinates_sha256=done['training_coordinates_sha256'])
    result.update(isolation_implementation_hashes=conditioned.parent.implementation_hashes(),
        residual_implementation_hashes=conditioned.implementation_hashes(), residual_native_fold_exact=True,
        own_core_gradient_exclusion_exact_192steps=True, separate_block_clipping_verified=True,
        additional_paired_objective=True, historical13_bitwise_replay_claimed=False)
    dump(a.out, result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--trial', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--split', choices=['tune', 'audit'], required=True)
    p.add_argument('--seed', type=int, required=True); run(p.parse_args())
