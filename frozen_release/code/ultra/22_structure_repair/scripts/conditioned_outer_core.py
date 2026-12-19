"""Unregistered prototype: outer input coordinates, unchanged native inference.

No fitted coefficients, default checkpoint, or model promotion is included.
"""
import torch
import torch.nn.functional as F
import conditioned_paired_residual as parent
from repair_conditioned_transport_trial import ConditionedInner


class OuterConditionedIntensity(torch.nn.Module):
    def __init__(self, head, transform):
        super().__init__()
        if head.out_channels != 2:
            raise ValueError('Expected separate inner/outer intensity channels')
        self.padding = head.padding
        self.inner_weight = torch.nn.Parameter(torch.zeros_like(head.weight[:1]))
        self.inner_bias = torch.nn.Parameter(torch.zeros_like(head.bias[:1]))
        outer = torch.nn.Conv3d(head.in_channels, 1, head.kernel_size, padding=head.padding).to(head.weight)
        self.outer = ConditionedInner(outer, transform)

    def native_coefficients(self):
        outer_weight, outer_bias = self.outer.native_coefficients()
        return torch.cat([self.inner_weight, outer_weight], 0), torch.cat([self.inner_bias, outer_bias], 0)

    def forward(self, x):
        # Use one two-output convolution, matching the exported native operator.
        weight, bias = self.native_coefficients()
        return F.conv3d(x, weight, bias, padding=self.padding)


def conditioned_model(head, core_transforms, residual_transform, outer_transform):
    model = parent.conditioned_model(head, core_transforms, residual_transform)
    model.delta.intensity = OuterConditionedIntensity(model.delta.intensity, outer_transform)
    model.delta.outer_transport = ConditionedInner(model.delta.outer_transport, outer_transform)
    if sum(p.numel() for p in model.delta.parameters()) != 4056:
        raise RuntimeError('Unexpected capacity')
    return model


def native_state(model):
    state = {k:v for k,v in parent.native_state(model).items()
             if not k.startswith(('intensity.', 'outer_transport.'))}
    for name in ['intensity', 'outer_transport']:
        weight, bias = getattr(model.delta, name).native_coefficients()
        state[name+'.weight'] = weight.detach().clone()
        state[name+'.bias'] = bias.detach().clone()
    return state


NativeAdapter = parent.NativeAdapter
clip_isolated_gradients = parent.clip_isolated_gradients
