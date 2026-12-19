"""Prototype: fixed input coordinates for the isolated paired residual.

No additional inference capacity; export the original14/16 native schema.
AdamW/clip act in changed residual coordinates; not merely input scaling.
"""
import torch
import paired_intensity_isolation as isolation
from repair_conditioned_transport_trial import ConditionedInner


def conditioned_model(head, core_transforms, residual_transform):
    model=isolation.conditioned_model(head,core_transforms)
    model.delta.paired_intensity=ConditionedInner(model.delta.paired_intensity,residual_transform)
    if sum(p.numel() for p in model.delta.parameters())!=4056:raise RuntimeError('Capacity changed')
    return model


def native_state(model):
    state=isolation.native_state(model)
    state={k:v for k,v in state.items() if not k.startswith('paired_intensity.')}
    weight,bias=model.delta.paired_intensity.native_coefficients()
    state.update({'paired_intensity.weight':weight.detach().clone(),'paired_intensity.bias':bias.detach().clone()})
    return state


clip_isolated_gradients=isolation.clip_isolated_gradients
NativeAdapter=isolation.IsolatedPairedAdapter
