"""Training-isolated paired residual prototype; no registered quality trial yet.

Keep trial13 core's original objective/update path, while the paired-only
residual receives its own photometric objective. The new block requires
separate gradient clipping, so this is NOT the old joint training objective.
"""
import torch
from torch.func import functional_call
from repair_paired_intensity_trial import PairedIntensityAdapter
import repair_conditioned_transport_trial as conditioned
from repair_branch_transport_trial import BranchTransportAdapter, PURPOSES

class IsolatedPairedAdapter(PairedIntensityAdapter):
    def core_forward(self, feature, gate, *, purpose):
        return BranchTransportAdapter.forward(self, feature, gate, purpose=purpose)

    def paired_training_prediction(self, feature, gate):
        # Detach every parameter except the dedicated residual. Inference stays
        # exactly the existing14 forward and retains its single cumulative cap.
        detached = {name: value.detach() for name,value in self.named_parameters()
                    if not name.startswith('delta.paired_intensity.')}
        return functional_call(self, detached, (feature,gate), {'purpose':'paired'}, strict=False)

    def parameter_blocks(self):
        core = [p for name,p in self.delta.named_parameters() if not name.startswith('paired_intensity.')]
        residual = list(self.delta.paired_intensity.parameters())
        if {id(p) for p in core} & {id(p) for p in residual}: raise RuntimeError('Blocks overlap')
        if len(core)+len(residual) != len(list(self.delta.parameters())): raise RuntimeError('Missing parameter')
        return core,residual


def conditioned_model(head, transforms):
    model=IsolatedPairedAdapter(head)
    if set(transforms) != set(PURPOSES): raise ValueError('Both transforms required')
    for purpose in PURPOSES:
        model.delta.inner_transport[purpose]=conditioned.ConditionedInner(model.delta.inner_transport[purpose],transforms[purpose])
    if sum(p.numel() for p in model.delta.parameters()) != 4056: raise RuntimeError('Capacity changed')
    return model


def clip_isolated_gradients(model):
    core,residual=model.parameter_blocks()
    # Core receives exactly trial13's clip. The residual cannot change this norm.
    # Each block <=1; the combined norm can reach sqrt(2), unlike old global<=1.
    return tuple(torch.nn.utils.clip_grad_norm_(parameters,1.) for parameters in [core,residual])


native_state = conditioned.native_state

