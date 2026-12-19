"""Original immutable trial verification plus explicit-purpose architecture checks."""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import torch
import repair_branch_transport_trial as branch
import verify_gated_trial as original
from repair_decoder_trial import protocol, torch_read
from server_diagnosis import dump, sha


def run(a):
    branch.install(a.trial); spec = protocol(a.trial)
    smoke = json.loads((a.trial/'ROUTING_SMOKE.json').read_text())
    if (smoke['status'] != 'PASS_EXPLICIT_PURPOSE_ROUTING' or smoke['protocol_sha256'] != sha(a.trial/'PROTOCOL.json')
            or smoke['optimizer_updates'] != 0 or smoke['both_purpose_control_maxabs'] != 0
            or len(smoke['cases']) != 8 or [r['purpose'] for r in smoke['cases']] != ['paired', 'generated']*4
            or not all(r['unused_heads_disconnected'] and r['initial_identity_exact'] for r in smoke['cases'])):
        raise RuntimeError('Routing smoke incomplete')
    evaluation = json.loads((a.trial/f'evaluation_{a.split}_seed{a.seed}/COMPLETE.json').read_text())
    expected = {'paired': 'paired', 'lesion': 'generated', 'null': 'generated', 'variants': [0, 1]}
    if (evaluation['routing'] != expected or not evaluation['cumulative_cap_pass']
            or evaluation['implementation_sha256'] != spec['branch_implementation_hashes']['evaluate_branch_transport.py']
            or evaluation['protocol_sha256'] != sha(a.trial/'PROTOCOL.json')):
        raise RuntimeError('Evaluation routing/scope changed')
    for arm in ['B1_original', 'B3_boundary']:
        ck = torch_read(a.trial/f'{arm}_seed{a.seed}/head.pt')
        done = json.loads((a.trial/f'{arm}_seed{a.seed}/TRAIN_COMPLETE.json').read_text())
        state = ck['delta_state']
        keys = {'intensity.weight', 'intensity.bias', 'outer_transport.weight', 'outer_transport.bias'}
        keys |= {'inner_transport.'+p+'.'+s for p in branch.PURPOSES for s in ['weight', 'bias']}
        if set(state) != keys or sum(x.numel() for x in state.values()) != branch.PARAMETERS:
            raise RuntimeError('Branch checkpoint architecture differs')
        if arm == 'B1_original':
            if any(torch.count_nonzero(v) for k, v in state.items() if not k.startswith('intensity.')):
                raise RuntimeError('Control transport changed')
        elif done['branch_implementation_hashes'] != spec['branch_implementation_hashes']:
            raise RuntimeError('Branch training provenance missing')
    original.run(a)
    result = json.loads(a.out.read_text())
    result.update(explicit_purpose_routing_verified=True, both_purpose_control_parity_exact=True,
                  branch_implementation_hashes=spec['branch_implementation_hashes'], cumulative_cap_verified=True)
    dump(a.out, result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trial', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', choices=['tune', 'audit'], required=True); p.add_argument('--seed', type=int, required=True)
    run(p.parse_args())
