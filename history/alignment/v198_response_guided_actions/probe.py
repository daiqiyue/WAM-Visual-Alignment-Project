"""Draw different action paths from the identical native visual evidence."""

from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v195_clean_action_response import screen as physical
from v196_visual_action_response import probe as visual


BASE = Path(__file__).resolve().parent
PLAN = BASE/'plan.json'
OFFSETS = (0, 1_200_007, 2_400_031)


def freeze():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not PLAN.exists()
    p=visual.checked()
    labels=physical.read(physical.SOURCE)['rows']['validation']
    keys=sorted({(r['window']['episode_index'],r['window']['frame']) for r in labels})
    assert len(keys)==837 and len({ep for ep,_ in keys})==64
    sources=(Path(__file__), BASE/'PROBE_GPU.sbatch', BASE/'judge.py', BASE/'JUDGE_CPU.sbatch',
             physical.PLAN, physical.SOURCE, visual.PLAN, BASE.parent/'v197_visual_control_interaction/plan.json',
             BASE.parent/'v124_future_noise_medoid/plan.json')
    plan=dict(utc=now(), clean_only=True, keys=keys, action_offsets=OFFSETS, shared_video_draw=True,
              checkpoint_sha256=p['checkpoint'], qualifying_margin=.98,
              criterion='On moving clean windows the selected full and first-four continuous action MAE must be below all deployable controls; at most 1% static degradation and no gripper changes.',
              sources={str(f):sha(f) for f in sources})
    plan['identity_sha256']=digest(plan)
    write(PLAN,plan)


def checked():
    p=physical.read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['clean_only'] and tuple(p['action_offsets'])==OFFSETS
    assert all(sha(f)==h for f,h in p['sources'].items())
    return p


def action_draws(rt,obs,seed):
    import torch

    hidden,info=rt.action_conditioning_pass(obs,seed)
    assert not info['GT_future_in_condition']
    memory=rt.memories(hidden,obs)
    state=np.stack([np.sin(obs.proprio),np.cos(obs.proprio)],axis=-1).reshape(1,1,-1)
    state=torch.from_numpy(state).cuda().float()
    bounds=[np.asarray(rt.adapter.stats[k]) for k in ('min','max')]
    low,high=bounds
    mask=rt.adapter.stats.get('mask',np.ones_like(low,dtype=bool))
    candidates=[]
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for offset in OFFSETS:
            torch.manual_seed(seed+1+offset)
            torch.cuda.manual_seed_all(seed+1+offset)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                x=rt.model.action_model.predict_action(memory,state)
            assert rt.model.action_model.routing_trace==list(range(8))*4 and rt.model.action_model._memories is None
            x=x[0,:,:7].float().cpu().numpy().clip(-1,1)
            x[:,6]=np.where(x[:,6]<.5,0,1)
            candidates.append(np.where(mask,.5*(x+1)*(high-low)+low,x))
    values=np.stack(candidates)
    assert values.shape==(3,8,7) and np.isfinite(values).all()
    return values


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v121_adapter_interpolation.evaluate_gpu import fixture_current
    from v124_future_noise_medoid import screen
    from wrappers.models import CurrentObservation

    device=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    plan=checked(); base=screen.checked()
    assert base['checkpoint_sha256']==plan['checkpoint_sha256']
    job=os.environ['SLURM_JOB_ID']; out=BASE/f'GPU_{job}';out.mkdir()
    rt=screen.restore(out/'runtime',base)
    rt.model.eval()
    original=fingerprint(rt.model)
    fixtures={}
    with torch.no_grad():
        for name,f in base['clean_replay_fixtures'].items():
            obs=fixture_current(f); seed=f['video_seed']
            cpu,gpu=torch.get_rng_state(),torch.cuda.get_rng_state()
            output=action_draws(rt,obs,seed)
            assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())
            assert np.array_equal(output[0],rt.predict_action(obs,seed)) and screen.action_sha(output[0])==f['expected_action_sha256']
            fixtures[name]=screen.action_sha(output[0])
        write(out/'initial_readback.json',dict(utc=now(),job=job,plan=plan['identity_sha256'],fixture_actions_exact=fixtures,
              single_video_forward=True,action_only_seed_offsets=OFFSETS,global_rng_unchanged=True))
        data=Windows('validation')
        specs={r['episode_index']:r for r in data.episodes}
        blocks=[]
        for i,(episode,frame) in enumerate(plan['keys'],1):
            table,images=data.episode(episode)
            row=table.iloc[frame]
            assert int(row['frame_index'])==frame and int(row['episode_index'])==episode
            current=CurrentObservation(images['image'][frame].copy(),images['wrist_image'][frame].copy(),
                      np.asarray(row['observation.state'],dtype=np.float32).copy(),specs[episode]['instruction'])
            blocks.append(action_draws(rt,current,196000+10000*episode+frame))
            if i%100==0 or i==len(plan['keys']):print(i,len(plan['keys']),flush=True)
    assert fingerprint(rt.model)==original and rt.teacher is None
    path=out/'proposals.npz'
    np.savez_compressed(path,keys=np.asarray(plan['keys']),actions=np.asarray(blocks),
                        min=rt.adapter.stats['min'],max=rt.adapter.stats['max'],mask=rt.adapter.stats['mask'])
    write(out/'completed.json',dict(utc=now(),job=job,node=device['NodeList'],plan=plan['identity_sha256'],
          source=str(path),sha256=sha(path),only_original_clean_observations=True,fixtures_matched=fixtures,
          unchanged_policy=True,shared_video_forward=True,policy_updates=0,new_rollouts=0))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--freeze',action='store_true'); args=cli.parse_args()
    freeze() if args.freeze else run()
