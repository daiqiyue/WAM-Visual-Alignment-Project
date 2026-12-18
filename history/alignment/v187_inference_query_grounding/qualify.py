"""Differentiate object grounding through the original first inference query."""

from argparse import ArgumentParser
import os
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import read, slurm_done
from v179_dense_wrist_alignment.qualify import direct_wrist
from v186_action_attention_grounding import probe as attention


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'


def first_from_noise(runtime, observation, memories, seed):
    import torch

    head = runtime.model.action_model
    actor = head.native
    reader = attention.first_reader(runtime)
    # Every denoising count starts at the same t=1; the one-step Euler update
    # happens after the observed Q and K and its output is unused here.
    assert actor.num_inference_timesteps == 4
    context = [m.to(actor.dtype) for m in memories]
    state = np.stack([np.sin(observation.proprio), np.cos(observation.proprio)], axis=-1).reshape(1, 1, -1)
    state = torch.from_numpy(state).to(device=context[0].device, dtype=actor.dtype)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed+1)
        torch.cuda.manual_seed_all(seed+1)
        with head.routed(context), attention.capture(reader) as seen, torch.autocast('cuda', dtype=torch.bfloat16):
            with patch.object(actor, 'num_inference_timesteps', 1):
                actor.predict_action.__wrapped__(actor, context[0], state)
    assert actor.num_inference_timesteps == 4 and head._memories is None
    assert head.routing_trace == list(range(8))
    assert seen['mask'] == [True] and len(seen['q']) == len(seen['k']) == 1
    return seen['q'][0], seen['k'][0]


def objective(runtime, current, row, seed):
    hidden, meta = runtime.action_conditioning_pass(current, seed)
    assert not meta['GT_future_in_condition'] and meta['camera_order'] == ['external', 'wrist']
    memories = runtime.memories(hidden, current)
    q, k = first_from_noise(runtime, current, memories, seed)
    distribution = attention.wrist_log_distribution(q, k, attention.first_reader(runtime).heads)
    return attention.loss(distribution, attention.labels.label_density([row])[0, 1]), memories[0]


def freeze():
    from v124_future_noise_medoid.screen import PLAN as NATIVE
    from v186_action_attention_grounding import audit as attention_audit

    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES') and attention.tests()
    base = attention.checked()
    lineage = read(attention.BASE/'submission.json')
    verified = attention.BASE/'verified.json'
    proof = read(verified)
    slurm_done(str(proof['job']))
    slurm_done(str(lineage['audit']))
    assert proof['job']==lineage['probe'] and proof['current_wrist_direct'] and proof['original_clean_only']
    assert proof['policy_updates']==proof['new_rollouts']==0 and proof['total_actual_inference_calls']==932
    assert all(min(v)>0 for v in proof['gradients'].values())
    files = (Path(__file__), BASE/'audit.py', BASE/'QUALIFY_GPU.sbatch', NATIVE, attention.PLAN, verified,
             Path(attention.__file__), Path(attention_audit.__file__), Path(base['source']))
    plan=dict(utc=now(),checkpoint=base['checkpoint'],source=base['source'],samples=base['gradients'],
              original_clean_only=True, auxiliary_inputs='current observation plus the original first action sampler noise',
              sources={str(f):sha(f) for f in files})
    plan['identity_sha256']=digest(plan)
    write(PLAN,plan)


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['original_clean_only'] and all(sha(f)==h for f,h in p['sources'].items())
    return p


def run():
    import torch
    from v6.checkpoint import rng
    from v6.data import Windows
    from v34.verify_training import same_values
    from v67_arps.utils import fingerprint
    from v124_future_noise_medoid.screen import checked as native_plan, restore
    from v159_carried_region_alignment.qualify import actor

    device=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=checked(); base=native_plan()
    assert p['checkpoint']==base['checkpoint_sha256']
    job=os.environ['SLURM_JOB_ID']; out=BASE/f'GPU_{job}'; out.mkdir()
    rt=restore(out/'runtime',base)
    identity=fingerprint(rt.model); reader=attention.first_reader(rt)
    data=Windows('train');labels=read(p['source'])['rows']['train']
    video=[v for v in rt.e.transformer.parameters() if v.requires_grad]
    query=[v for v in reader.to_q.parameters() if v.requires_grad]
    assert video and query
    gradients=[]
    for i,w in enumerate(p['samples']):
        row=next(r for r in labels if r['window']==w)
        item=data.at(w); observation=item['current']; seed=187000+i
        rt.model.eval()
        with torch.no_grad():
            before=rng()
            with attention.capture(reader) as real:
                rt.predict_action(observation,seed)
            features,meta=rt.action_conditioning_pass(observation,seed)
            assert not meta['GT_future_in_condition']
            q,k=first_from_noise(rt,observation,rt.memories(features,observation),seed)
            assert real['mask']==[True]*4 and len(real['q'])==len(real['k'])==4
            assert torch.equal(q,real['q'][0]) and torch.equal(k,real['k'][0]) and same_values(before,rng())
        rt.train_mode()
        main,main_memory=actor(rt,item,187100+i)
        scale_reference,=torch.autograd.grad(main,main_memory)
        del main,main_memory
        before=rng()
        aux,memory=objective(rt,observation,row,seed)
        assert same_values(before,rng())
        direct,*parts=torch.autograd.grad(aux,[memory,*video,*query],allow_unused=True)
        direct_wrist(direct)
        norms=[sum(float(x.float().square().sum()) for x in group if x is not None)**.5
               for group in (parts[:len(video)],parts[len(video):])]
        ratio=float(scale_reference.float().norm()/direct.float().norm())
        assert np.isfinite(norms+[ratio]).all() and min(norms+[ratio])>0
        gradients.append(dict(window=w,first_query_and_key_bitwise_equal=True,direct_wrist_only=True,
                         video_lora_norm=norms[0],action_q_lora_norm=norms[1],action_to_aux_ratio=ratio,loss=float(aux.detach())))
    assert rt.teacher is None and fingerprint(rt.model)==identity
    write(out/'completed.json',dict(utc=now(),job=job,node=device['NodeList'],plan=p['identity_sha256'],
          ordinary_action_loss_uses_original_labels=True,auxiliary_inputs_include_expert_actions=False,
          gradients=gradients,calibration=.15*median(x['action_to_aux_ratio'] for x in gradients),
          weights_unchanged=True,policy_updates=0,new_rollouts=0))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--freeze',action='store_true');args=cli.parse_args()
    freeze() if args.freeze else run()
