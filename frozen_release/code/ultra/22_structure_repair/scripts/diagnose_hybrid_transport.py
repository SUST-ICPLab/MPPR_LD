"""Fixed complementarity check of learned fit transport and intensity correction.

No new fitting or hyperparameter selection. Read exactly the sixteen fit-check
sources from the transport diagnostic. The oracle displacement is never used.
"""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
import diagnose_transport_prediction as transport
import repair_separated_trial as separated
import repair_generated_trial as generated
import repair_gated_trial as shared
from repair_geometry_trial import GeometryAdapter
from repair_sideaware_trial import signed_gate
from repair_decoder_trial import protocol, private_path, torch_read, tail_model
from diagnose_edge_position import summarize
from independent_boundary_metrics import otsu_contour, compare_contours
from server_diagnosis import dump, sha, build_anatomical_support


def combine(base, corrected, transported, strength):
    delta = np.clip(corrected+transported-2*base, -.15*strength, .15*strength)
    return np.where(strength > 0, np.clip(base+delta, -1, 1), base).astype(np.float32)


def register(a):
    private_path(a.out); a.out.mkdir(exist_ok=False); separated.install(a.trial)
    source = json.loads((a.transport/'PROTOCOL.json').read_text())
    if source['trial_protocol_sha256'] != sha(a.trial/'PROTOCOL.json'): raise RuntimeError('Source trial mismatch')
    if json.loads((a.transport/'RESULT.json').read_text())['status'] != 'FIT_ONLY_MATCHED_TRANSPORT_PREDICTION': raise RuntimeError('Incomplete diagnostic')
    dump(a.out/'PROTOCOL.json', {'status':'REGISTERED_BEFORE_FIXED_HYBRID_TRANSPORT_DIAGNOSTIC',
        'implementation_sha256':sha(Path(__file__)), 'transport_implementation_sha256':sha(Path(transport.__file__)),
        'trial_protocol_sha256':sha(a.trial/'PROTOCOL.json'), 'transport_protocol_sha256':sha(a.transport/'PROTOCOL.json'),
        'transport_weights_sha256':sha(a.transport/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt'),
        'sources':source['fit_check'], 'variant':0, 'optimizer_updates':0,
        'models':['B0','repair07','linear_transport','fixed_hybrid'],
        'combination':'Sum repair07 predicted intensity delta and linear-transport predicted delta from the same B0, then clamp total delta to +/-0.15*original strength once. Coefficients fixed at 1 each, no tuning.',
        'limits':'Adaptive fit-check reuse, not independent validation. Transport weights saw16 fit sources; repair07 sawall32. No source intensity in either correction; real MRI only scores results. Single variant, no diversity or full acceptance, no tune/audit.'})


def run(a):
    shared.setup(); private_path(a.out); separated.install(a.trial); spec = protocol(a.trial)
    reg = json.loads((a.out/'PROTOCOL.json').read_text())
    for path,key in [(Path(__file__),'implementation_sha256'),(Path(transport.__file__),'transport_implementation_sha256'),
                     (a.trial/'PROTOCOL.json','trial_protocol_sha256'),(a.transport/'PROTOCOL.json','transport_protocol_sha256'),
                     (a.transport/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt','transport_weights_sha256')]:
        if sha(path) != reg[key]: raise RuntimeError('Registered dependency changed')
    if (a.out/'RESULT.json').exists(): raise RuntimeError('Refusing overwrite')
    if reg['sources'] != spec['splits']['fit'][1::2]: raise RuntimeError('Scope mismatch')
    tk = torch_read(a.transport/'DIAGNOSTIC_WEIGHTS_PRIVATE.pt')
    if tk['protocol_sha256'] != sha(a.transport/'PROTOCOL.json'): raise RuntimeError('Weights scope mismatch')
    weights = tk['weights']['linear_transport']
    ae = shared.base_model(a); model = GeometryAdapter(tail_model(ae)); del ae
    path = a.trial/'B3_boundary_seed20260920/head.pt'; ck = torch_read(path)
    if ck['protocol_sha256'] != sha(a.trial/'PROTOCOL.json') or sha(path) != json.loads((path.parent/'TRAIN_COMPLETE.json').read_text())['head_sha256']:
        raise RuntimeError('Checkpoint mismatch')
    model.delta.load_state_dict(ck['delta_state']); records = generated.cache_records(a)
    rows = {kind:{arm:[] for arm in reg['models']} for kind in ['paired','generated']}
    with torch.no_grad():
        for n,source in enumerate(reg['sources'],1):
            item = shared.cache_item(spec,source,'fit'); gate = signed_gate(item); strength = gate[0,0].abs().cpu().numpy()
            envelope = item['envelope'].numpy().astype(bool); target = item['target'][0].numpy(); lesion = item['lesion'][0].numpy().astype(bool)
            gen = generated.generated_item(a,spec,source,records)
            ref,_ = otsu_contour(target); rs = build_anatomical_support(target,lesion)[0].astype(bool)
            for kind,feature in [('paired',item['features']),('generated',gen['features'][0])]:
                f = feature[None].cuda(); base = torch.tanh(model.base(f))[0,0].cpu().numpy(); corrected = model(f,gate)[0,0].cpu().numpy()
                extras,normal,_ = transport.geometry_inputs(base,envelope)
                moved = transport.warp_prediction(base,normal,transport.predict_displacement(f,gate,extras,weights),strength)
                images = {'B0':base,'repair07':corrected,'linear_transport':moved,'fixed_hybrid':combine(base,corrected,moved,strength)}
                bvalues = None
                for arm,array in images.items():
                    if not np.array_equal(array[strength == 0],base[strength == 0]) or np.max(abs(array-base)-.15*strength) > 1e-6:
                        raise RuntimeError('Protection/cumulative cap failed')
                    contour,_ = otsu_contour(array)
                    values = {'boundary_l1':float(abs(array-target)[item['boundary'][0].numpy().astype(bool)].mean()),
                        'outer_l1':float(abs(array-target)[item['outer_band'].numpy().astype(bool)].mean()),
                        'asd':compare_contours(contour,ref)['independent_asd_vox'],
                        'support_absdelta':float(abs(build_anatomical_support(array,lesion)[0].astype(bool).mean()-rs.mean()))}
                    if arm == 'B0': bvalues = values.copy()
                    values.update({k+'_ratio_vs_B0':v/max(bvalues[k],1e-8) for k,v in values.copy().items()}); rows[kind][arm].append(values)
            dump(a.out/'CASES_PRIVATE.json',{'sources':reg['sources'][:n],'metrics':rows})
            print(f'HYBRID TRANSPORT {n}/16',flush=True)
    dump(a.out/'RESULT.json',{'status':'FIXED_FIT_HYBRID_DIAGNOSTIC_NOT_CANDIDATE','n_fit_sources':len(reg['sources']),'optimizer_updates':0,
        'metrics':{kind:{arm:summarize(v) for arm,v in arms.items()} for kind,arms in rows.items()},
        'protocol_sha256':sha(a.out/'PROTOCOL.json'),'limits':reg['limits']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode',choices=['register','evaluate'])
    for name in ['asset-root','trial','transport','out']:p.add_argument('--'+name,type=Path,required=True)
    a = p.parse_args(); (register if a.mode == 'register' else run)(a)
