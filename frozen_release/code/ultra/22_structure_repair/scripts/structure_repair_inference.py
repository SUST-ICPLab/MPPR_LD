"""Explicit source-assisted inference for the native repair17 architecture.

This module itself is not a promotion decision. Use only a separately verified
checkpoint. Inputs carry no subject ID, split label or source MRI intensity.
The protected lesion mask must be identical across lesion/null variants of a
source, matching the registered experiment. Work grid is128^3, latent grid64^3.
"""
import numpy as np
import torch
from scipy import ndimage
from repair_paired_intensity_trial import PairedIntensityAdapter
from server_diagnosis import upsample_blocks, downsample_blocks


def binary_grid(value, name):
    if isinstance(value,torch.Tensor): value=value.detach().cpu().numpy()
    value=np.asarray(value)
    if value.shape!=(128,128,128) or not np.isfinite(value).all() or not np.isin(value,[0,1]).all():
        raise ValueError(name+' must be a finite binary128^3 array on the common work grid')
    return value.astype(bool,copy=True)


def condition_geometry(source_support, protected_lesion):
    support=binary_grid(source_support,'source_support')
    lesion=binary_grid(protected_lesion,'protected_lesion')
    if not support.any():raise ValueError('source_support must be nonempty')
    labels,_=ndimage.label(support,structure=np.ones((3,3,3)))
    counts=np.bincount(labels.ravel());counts[0]=0
    envelope=ndimage.binary_fill_holes(labels==int(counts.argmax()))
    inside=ndimage.distance_transform_edt(envelope)
    outside=ndimage.distance_transform_edt(~envelope)
    distance=np.where(envelope,inside,outside)
    magnitude=np.clip((3.-distance)/2.,0.,1.).astype(np.float32)
    magnitude[ndimage.binary_dilation(lesion,iterations=4)]=0
    signed=np.where(envelope,magnitude,-magnitude)
    normal=np.stack(np.gradient(inside-outside)).astype(np.float32)
    normal/=np.maximum(np.sqrt((normal**2).sum(0)),1e-6)
    return signed,normal


def validate_latent(value,shape,name):
    if not isinstance(value,torch.Tensor) or value.shape!=shape or value.dtype!=torch.float32 or not torch.isfinite(value).all():
        raise ValueError(name+' must have the registered float32 shape and finite values')


class StructureRepairDecoder(torch.nn.Module):
    """Own a frozen AE and repaired tail; explicit purpose is mandatory."""
    def __init__(self,autoencoder,delta_state):
        super().__init__()
        if tuple(autoencoder.input_shape)!=(128,128,128) or autoencoder.latent_channels!=2:
            raise ValueError('Frozen AE work-grid/latent contract differs')
        if autoencoder.decoder[-2].weight.dtype!=torch.float32:
            raise ValueError('Registered inference uses float32')
        self.autoencoder=autoencoder.eval().requires_grad_(False)
        self.adapter=PairedIntensityAdapter(autoencoder.decoder[-2])
        if any(not torch.isfinite(v).all() for v in delta_state.values()):raise ValueError('Nonfinite repair weights')
        self.adapter.delta.load_state_dict(delta_state,strict=True)
        self.adapter.eval().requires_grad_(False)
        if sum(p.numel() for p in self.adapter.delta.parameters())!=4056:raise ValueError('Native architecture differs')
        self.eval()

    @property
    def device(self):return self.adapter.base.weight.device

    @torch.inference_mode()
    def decode_physical(self,latent,source_support,protected_lesion,*,purpose):
        if purpose not in ['paired','generated']:raise ValueError('Explicit paired or generated purpose required')
        validate_latent(latent,(1,2,64,64,64),'physical latent')
        signed,normal=condition_geometry(source_support,protected_lesion)
        gate=torch.from_numpy(signed)[None,None].to(self.device)
        gate.transport_normal=torch.from_numpy(normal)[None].to(self.device)
        feature=self.autoencoder.decoder[:-2](self.autoencoder.conv_decode(latent.to(self.device)))
        output=self.adapter(feature,gate,purpose=purpose)
        baseline=torch.tanh(self.adapter.base(feature))
        if (not torch.isfinite(output).all() or not torch.equal(output[gate==0],baseline[gate==0])
                or float((abs(output-baseline)-.15*abs(gate)).max())>1e-6):
            raise RuntimeError('Inference protection/cumulative cap check failed')
        return output

    @torch.inference_mode()
    def decode_multiscale(self,low,residual,parent_mean,parent_std,source_support,protected_lesion,*,purpose):
        validate_latent(low,(1,2,16,16,16),'normalized low latent')
        validate_latent(residual,(1,2,64,64,64),'normalized residual latent')
        if low.device!=residual.device:raise ValueError('Latent components must share a device')
        parent=upsample_blocks(low)+residual
        q=float(downsample_blocks(residual).abs().max())
        preservation=float((downsample_blocks(parent)-low).abs().max())
        if q>1e-5 or preservation>1e-5:raise RuntimeError('Original latent Q/low invariant failed')
        mean=torch.as_tensor(parent_mean,dtype=torch.float32,device=self.device)
        std=torch.as_tensor(parent_std,dtype=torch.float32,device=self.device)
        if mean.numel()!=2 or std.numel()!=2 or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not (std>0).all():
            raise ValueError('Two-channel frozen parent normalization required')
        physical=parent.to(self.device)*std.reshape(1,2,1,1,1)+mean.reshape(1,2,1,1,1)
        output=self.decode_physical(physical,source_support,protected_lesion,purpose=purpose)
        return output,{'q_blockmean_maxabs':q,'low_preservation_maxabs':preservation,
            'scope':'Unchanged normalized input latents; not decoded image frequencies'}
