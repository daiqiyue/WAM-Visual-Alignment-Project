"""Replace privileged object coordinates with the frozen native action memory."""

from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v195_clean_action_response import screen as physical


BASE = Path(__file__).resolve().parent
PLAN = BASE/'plan.json'
PHASES = ('train','validation')


def freeze():
    benchmark=physical.BASE/'completed.json'
    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    result=physical.read(benchmark)
    previous=physical.read(physical.PLAN)
    assert result['plan']==previous['identity_sha256'] and result['clean_only']
    assert result['new_rollouts']==result['new_policy_updates']==0
    moving=result['results']['moving']['contrast']
    assert all(row['episode_bootstrap_95_m'][1]<0 for row in moving.values())
    base_plan=BASE.parent/'v124_future_noise_medoid/plan.json'
    base=physical.read(base_plan)
    sources=(Path(__file__), BASE/'PROBE_GPU.sbatch', BASE/'AUDIT_CPU.sbatch', physical.PLAN,
             benchmark, physical.SOURCE, physical.SPLIT, base_plan, BASE/'audit.py', Path(physical.__file__))
    plan=dict(utc=now(),clean_only=True,orientation='end-effector frame at query time',
              phases=list(PHASES),checkpoint=base['checkpoint_sha256'],
              sources={str(f):sha(f) for f in sources})
    plan['identity_sha256']=digest(plan)
    write(PLAN,plan)


def checked():
    plan=physical.read(PLAN)
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert plan['clean_only'] and all(sha(f)==h for f,h in plan['sources'].items())
    return plan


def run():
    import torch
    from v6.data import Windows
    from v66_arps.state import current_camera_tokens
    from v67_arps.utils import fingerprint
    from v124_future_noise_medoid import screen
    from wrappers.models import CurrentObservation

    device=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    plan=checked(); base=screen.checked()
    assert base['checkpoint_sha256']==plan['checkpoint']
    phase=PHASES[int(os.environ['SLURM_ARRAY_TASK_ID'])]
    job=os.environ['SLURM_JOB_ID']; out=BASE/f'GPU_{job}_{phase}';out.mkdir()
    rt=screen.restore(out/'runtime',base)
    rt.model.eval()
    original=fingerprint(rt.model)
    projection=(torch.randn(2048,16,generator=torch.Generator().manual_seed(19600))/2048**.5).cuda()
    data=Windows(phase); manifest=physical.read(physical.SPLIT)
    specs={r['episode_index']:r for r in manifest['episodes']}
    labels=physical.read(physical.SOURCE)['rows'][phase]
    keys=sorted({(r['window']['episode_index'],r['window']['frame']) for r in labels})
    values=[]
    with torch.no_grad():
        for i,(episode,frame) in enumerate(keys,1):
            spec=specs[episode]; assert spec['split']==phase
            table, images=data.episode(episode)
            row=table.iloc[frame]
            assert int(row['frame_index'])==frame and int(row['episode_index'])==episode
            state=np.asarray(row['observation.state'],dtype=np.float32).copy()
            obs=CurrentObservation(images['image'][frame].copy(),images['wrist_image'][frame].copy(),state,spec['instruction'])
            hidden,meta=rt.action_conditioning_pass(obs,196000+10000*episode+frame)
            assert not meta['GT_future_in_condition'] and meta['camera_order']==['external','wrist']
            first=rt.memories(hidden,obs)[0]
            grid=current_camera_tokens(first).reshape(2,14,14,2048).float()
            pooled=grid.reshape(2,2,7,2,7,2048).mean(dim=(2,4)).reshape(8,2048)
            encoded=torch.nn.functional.layer_norm(pooled,(2048,)) @ projection
            values.append(encoded.flatten().cpu().numpy())
            if i%200==0 or i==len(keys):
                print(phase,i,len(keys),flush=True)
    assert original==fingerprint(rt.model) and rt.teacher is None
    f=out/'observations.npz'
    np.savez_compressed(f,keys=np.asarray(keys),vision=np.asarray(values))
    write(out/'completed.json',dict(utc=now(),job=job,node=device['NodeList'],plan=plan['identity_sha256'],phase=phase,
          path=str(f),sha256=sha(f),keys=len(keys),only_current_clean_images=True,no_teacher=True,policy_weights_unchanged=True,
          policy_updates=0,new_rollouts=0))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--freeze',action='store_true')
    freeze() if cli.parse_args().freeze else run()
