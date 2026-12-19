"""Verify trial19 training coordinates, balance records and unchanged gates."""
import argparse,json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import torch
import repair_bounded_diversity_trial as trial
import verify_gated_trial as original
from repair_decoder_trial import protocol,torch_read
from server_diagnosis import dump,sha


def run(a):
    trial.install(a.trial);spec=protocol(a.trial)
    smoke=json.loads((a.trial/'BOUNDED_DIVERSITY_SMOKE.json').read_text())
    if (smoke['protocol_sha256']!=sha(a.trial/'PROTOCOL.json') or smoke['implementation_hashes']!=trial.implementation_hashes()
            or smoke['status']!='PASS_REAL_INPUT_BOUNDED_DIVERSITY_NOT_QUALITY' or smoke['optimizer_updates']!=8
            or smoke['saved_weights'] or smoke['parameters']!=4056
            or not all(smoke[k] for k in ['frozen_base_and_buffers_exact','native_fold_exact_all_steps','own_core_gradient_exclusion_exact'])):
        raise RuntimeError('Real input rule/coordinate smoke failed')
    run=a.trial/f'B3_boundary_seed{a.seed}';done=json.loads((run/'TRAIN_COMPLETE.json').read_text())
    state=torch_read(run/'TRAINING_COORDINATES_PRIVATE.pt');ck=torch_read(run/'head.pt')
    if (state['protocol_sha256']!=sha(a.trial/'PROTOCOL.json') or done['training_coordinates_sha256']!=sha(run/'TRAINING_COORDINATES_PRIVATE.pt')
            or done['bounded_diversity_implementation_hashes']!=trial.implementation_hashes()
            or not done['all_zero_initialization'] or not done['fixed_input_transforms_unchanged']
            or done['native_fold_maxabs']!=0 or done['native_fold_fit_sources']!=4
            or done['native_fold_purposes_and_variants']!=['paired','generated0','generated1']):
        raise RuntimeError('Invalid native/checkpoint provenance')
    fixed=trial.transforms(a.trial)
    model=trial.model_from(torch.nn.Conv3d(24,1,3,padding=1).cuda(),fixed)
    buffers={k:v.clone() for k,v in model.delta.named_buffers()}
    model.delta.load_state_dict(state['delta_state'],strict=True)
    if any(not torch.equal(v,buffers[k]) for k,v in model.delta.named_buffers()):raise RuntimeError('Fixed matrices differ')
    if not all(torch.isfinite(v).all() for v in state['delta_state'].values()):raise RuntimeError('Nonfinite coordinates')
    folded=trial.architecture.native_state(model)
    if set(folded)!=set(ck['delta_state']) or any(not torch.equal(v.cpu(),ck['delta_state'][k]) for k,v in folded.items()):
        raise RuntimeError('Independent coordinate folding differs')
    frame=pd.read_csv(run/'TRAIN_LOG.csv')
    if len(frame)!=192 or not np.isfinite(frame.select_dtypes(include='number').to_numpy()).all():raise RuntimeError('Incomplete/nonfinite log')
    if not frame.core_gradient_exclusion_maxabs.eq(0).all():raise RuntimeError('Residual altered core gradient')
    nc=frame.core_objective_gradient_norm.to_numpy();nd=frame.difference_gradient_norm.to_numpy();weight=frame.difference_weight.to_numpy()
    if (nc<=0).any() or (nd<0).any():raise RuntimeError('Missing objective gradients')
    ratio=frame.training_whole_diversity_ratio.to_numpy()
    expected_loss=np.maximum(trial.LOWER-ratio,0)+np.maximum(ratio-trial.UPPER,0)
    if (not frame.constraint_lower.eq(trial.LOWER).all() or not frame.constraint_upper.eq(trial.UPPER).all()
            or not np.allclose(frame.difference_loss,expected_loss,rtol=2e-5,atol=2e-7)):
        raise RuntimeError('Bounded training loss differs from registered interval')
    if (nd[(ratio>=trial.LOWER)&(ratio<=trial.UPPER)]!=0).any():
        raise RuntimeError('Inactive interval changed the gradient')
    expected=np.divide(nc,nd,out=np.zeros_like(nc),where=nd>0)
    if not np.allclose(weight,expected,rtol=1e-10,atol=1e-12):raise RuntimeError('Balance coefficient not norm-derived')
    tolerance=1e-6*np.maximum.reduce([nc*nc,nc*nd,np.full_like(nc,1e-12)])
    if (frame.combined_dot_core.to_numpy() < -tolerance).any() or (frame.combined_dot_difference.to_numpy() < -tolerance).any():
        raise RuntimeError('Common descent algebra not respected')
    if not np.allclose(frame.total,frame.core_total+frame.difference_weight*frame.difference_loss+frame.residual_total,rtol=2e-6,atol=1e-7):
        raise RuntimeError('Reported per-step loss accounting differs')
    post=frame[['core_postclip_norm','residual_postclip_norm']].to_numpy()
    if (post<0).any() or (post>1+1e-6).any() or (np.linalg.norm(post,axis=1)>np.sqrt(2)+1e-6).any():raise RuntimeError('Clipping contract differs')
    complete=json.loads((a.trial/f'evaluation_{a.split}_seed{a.seed}/COMPLETE.json').read_text())
    if (complete['routing']!={'paired':'paired','lesion':'generated','null':'generated','variants':[0,1]}
            or not complete['cumulative_cap_pass'] or complete['implementation_sha256']!=sha(Path(trial.previous.__file__).with_name('evaluate_conditioned_residual.py'))):
        raise RuntimeError('Native evaluation routing differs')
    control=torch_read(a.trial/f'B1_original_seed{a.seed}/head.pt')['delta_state']
    if any(torch.count_nonzero(v) for k,v in control.items() if not k.startswith('intensity.')):raise RuntimeError('Control acquired repair heads')
    original.run(a)
    result=json.loads(a.out.read_text())
    result.update(bounded_diversity_training_verified=True,balance_weight_norm_derived=True,
        extra_generated_variant_for_difference_preservation=True,training_constraint_interval=[trial.LOWER,trial.UPPER],
        active_constraint_steps=int((nd>0).sum()),fixed_input_coordinates_verified=True,
        native_fold_recomputed_exact=True,original_metrics_and_gates_unchanged=True,
        own_core_gradient_exclusion_exact_192steps=True,separate_block_clipping_verified=True,
        native_inference_parameters=4056,adamw_common_descent_guaranteed=False,
        bounded_diversity_implementation_hashes=trial.implementation_hashes())
    dump(a.out,result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['trial','out']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--split',choices=['tune','audit'],required=True)
    run(p.parse_args())
