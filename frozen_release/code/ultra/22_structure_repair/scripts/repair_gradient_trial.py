"""Paired local derivative supervision; never maximizes target-free sharpness."""
import argparse
import json
import shutil
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import torch
import repair_gated_trial as runner
import repair_sideaware_trial as side
from repair_decoder_trial import protocol,private_path,torch_read
from server_diagnosis import dump,sha


def boundary_gradient_l1(pred,target,mask):
    terms=[]
    for axis in [2,3,4]:
        first=[slice(None)]*5;second=first.copy()
        first[axis]=slice(None,-1);second[axis]=slice(1,None)
        region=mask[tuple(first)]*mask[tuple(second)]
        difference=(pred.diff(dim=axis)-target.diff(dim=axis)).abs()
        terms.append((difference*region).sum()/region.sum().clamp_min(1.))
    return torch.stack(terms).mean()


_original_full_loss=runner.full_loss
_training_arm=None


def augmented_loss(pred,batch,arm):
    loss,parts=_original_full_loss(pred,batch,arm)
    if _training_arm=='B3_boundary':
        term=boundary_gradient_l1(pred,batch['target'],batch['boundary'])
        loss=loss+term
        parts['paired_boundary_gradient_l1']=float(term.detach())
    return loss,parts


def prepare(a):
    prior=a.previous_trial
    old=protocol(prior)
    if json.loads((prior/'SELECTION.json').read_text())['selected'] is not None:raise RuntimeError('Prior branch not failed')
    if 'sideaware_implementation_sha256' not in old:raise RuntimeError('Requires completed side-aware trial')
    private_path(a.trial);a.trial.mkdir(exist_ok=False)
    spec=dict(old)
    spec.update(status='REGISTERED_BEFORE_LOCAL_DERIVATIVE_TRIAL',
        loss={'B1':'Same original-loss side-aware control reused exactly from repair03',
              'B3':'original + 1.0 paired boundary L1 + 1.0 paired boundary neighbor-difference L1, averaged over 3 axes; both endpoints inside boundary ROI'},
        rationale='Remaining generated surface error mainly lies in editable narrow band; average intensity correction alone under-improves contours. Test actual paired local derivative agreement, not unreferenced sharpening.',
        previous_trial_protocol_sha256=sha(prior/'PROTOCOL.json'),previous_trial_selection_sha256=sha(prior/'SELECTION.json'),
        gradient_implementation_sha256=sha(Path(__file__)),
        control_reuse={'original_protocol_sha256':sha(prior/'PROTOCOL.json'),
            'original_head_sha256':sha(prior/'B1_original_seed20260920/head.pt'),
            'reason':'Identical architecture, initialization, original objective, optimizer, seed, order and budget; no repeat control training'},
        scope='Same 32 fit / 12 tune / 12 unopened audit. Adaptive exploratory tune reuse. No threshold change or additional epochs.')
    dump(a.trial/'PROTOCOL.json',spec)
    cache=json.loads((prior/'CACHE_COMPLETE.json').read_text());cache['protocol_sha256']=sha(a.trial/'PROTOCOL.json')
    dump(a.trial/'CACHE_COMPLETE.json',cache)
    source=prior/'B1_original_seed20260920';dest=a.trial/source.name;dest.mkdir()
    ck=torch_read(source/'head.pt');original={k:v.clone() for k,v in ck['delta_state'].items()}
    if ck['protocol_sha256']!=sha(prior/'PROTOCOL.json'):raise RuntimeError('Control provenance mismatch')
    ck['protocol_sha256']=sha(a.trial/'PROTOCOL.json');ck['reused_from_head_sha256']=sha(source/'head.pt')
    torch.save(ck,dest/'head.pt')
    reread=torch_read(dest/'head.pt')
    if any(not torch.equal(v,reread['delta_state'][k]) for k,v in original.items()):raise RuntimeError('Reused control weights changed')
    shutil.copyfile(source/'TRAIN_LOG.csv',dest/'TRAIN_LOG.csv')
    done=json.loads((source/'TRAIN_COMPLETE.json').read_text())
    done.update(head_sha256=sha(dest/'head.pt'),reused_control=True,new_optimizer_updates=0,
        original_head_sha256=sha(source/'head.pt'),original_protocol_sha256=sha(prior/'PROTOCOL.json'))
    dump(dest/'TRAIN_COMPLETE.json',done)


def main():
    global _training_arm
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','train','evaluate','select'])
    for name in ['asset-root','trial']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--previous-trial',type=Path);p.add_argument('--arm',choices=runner.ARMS)
    p.add_argument('--seed',type=int,default=20260920);p.add_argument('--split',choices=['tune','audit'],default='tune')
    a=p.parse_args();private_path(a.trial)
    if a.mode=='prepare':prepare(a);return
    spec=protocol(a.trial)
    for file,key in [(Path(__file__),'gradient_implementation_sha256'),(Path(side.__file__),'sideaware_implementation_sha256'),
                     (Path(runner.__file__),'shared_runner_sha256')]:
        if sha(file)!=spec[key]:raise RuntimeError('Registered implementation changed')
    side.install();_training_arm=a.arm;runner.full_loss=augmented_loss
    if a.mode=='train':side.train(a)
    else:getattr(runner,a.mode)(a)


if __name__=='__main__':main()
