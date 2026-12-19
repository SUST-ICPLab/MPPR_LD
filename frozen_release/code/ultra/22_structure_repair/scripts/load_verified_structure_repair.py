"""Load a separately accepted repair decoder without changing frozen Step16C.

The private acceptance record binds the AE, adapter, normalization and evidence.
Inference receives only latent tensors, source support and protected lesion mask.
"""
import json
from pathlib import Path
import torch
from structure_repair_inference import StructureRepairDecoder
from server_diagnosis import sha,load_autoencoder,AE_HASH
from repair_decoder_trial import torch_read,setup


def validate_acceptance(record):
    if (record.get('status')!='PASS_FIXED_SOURCE_ASSISTED_REPAIR_ENGINEERING_ACCEPTANCE'
            or record.get('primary_seed')!=20260920
            or record.get('training_seeds')!=[20260920,20260921]
            or record.get('all_quality_gates_pass') is not True
            or record.get('real_inference_integration_exact') is not True
            or record.get('base_ae_sha256')!=AE_HASH
            or record.get('native_parameters')!=4056):
        raise RuntimeError('Completed two-seed audit and real inference acceptance required')
    if not record.get('required_evidence_sha256'):
        raise RuntimeError('Acceptance evidence missing')
    for name,digest in record['required_evidence_sha256'].items():
        if sha(Path(name))!=digest:raise RuntimeError('Accepted evidence changed')
    for label in ['autoencoder','repair_head']:
        item=record['model_files'][label]
        if sha(Path(item['path']))!=item['sha256']:raise RuntimeError('Accepted model changed')
    if record['model_files']['autoencoder']['sha256']!=AE_HASH:
        raise RuntimeError('Autoencoder identity differs')


def load_verified_decoder(acceptance_path):
    """Return frozen CUDA decoder and fixed parent normalization.

    Call decode_multiscale(..., purpose='paired' or 'generated') explicitly.
    Keep the same protected lesion mask for both lesion and null variants.
    """
    record=json.loads(Path(acceptance_path).read_text())
    validate_acceptance(record);setup()
    autoencoder=load_autoencoder(Path(record['model_files']['autoencoder']['path']),torch.device('cuda'))
    checkpoint=torch_read(Path(record['model_files']['repair_head']['path']))
    if (checkpoint['seed']!=record['primary_seed'] or checkpoint['base_ae_sha256']!=AE_HASH
            or checkpoint['protocol_sha256']!=record['trial_protocol_sha256']):
        raise RuntimeError('Accepted checkpoint metadata differs')
    decoder=StructureRepairDecoder(autoencoder,checkpoint['delta_state'])
    normalization=record['parent_normalization']
    return decoder,normalization
