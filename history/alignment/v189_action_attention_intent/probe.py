"""Read which of two original, simultaneously visible objects the actor attends to."""

from argparse import ArgumentParser
import os
from pathlib import Path
from statistics import median

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import read, slurm_done
from v171_same_scene_object_motion.probe import PLAN as ORIGINAL
from v186_action_attention_grounding import probe as spatial
from v187_inference_query_grounding import qualify as first


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
GRID = spatial.labels.GRID


def support(row):
    """Four nearest non-shared native wrist sites per object, in original order."""
    xy = (np.asarray([v['centers'][1] for v in row['objects']]) + .5) / 256
    d = np.linalg.norm(xy[:,None] - GRID[None], axis=-1)
    nearer = d.argmin(axis=0)
    indices = np.stack([np.argsort(np.where(nearer==i, d[i], np.inf), kind='stable')[:4] for i in range(2)])
    assert len(np.unique(indices))==8 and all(np.all(nearer[j]==i) for i,j in enumerate(indices))
    return indices


def loss(log_distribution, sites, moving_index):
    import torch

    cells = torch.as_tensor(sites, device=log_distribution.device, dtype=torch.long)
    pair = torch.logsumexp(log_distribution[cells],dim=1)
    return -pair.log_softmax(0)[moving_index]


def tests():
    import torch

    mid = lambda sample: (GRID[sample]*256-.5).tolist()
    row = dict(objects=[dict(centers=[mid(80),mid(14)]),dict(centers=[mid(84),mid(130)])])
    sites = support(row)
    assert sites[0][0]==14 and sites[1][0]==130
    states=torch.zeros(196,requires_grad=True)
    value=loss(states.log_softmax(0),sites,0)
    value.backward()
    assert torch.isclose(value,torch.tensor(np.log(2.),dtype=torch.float32))
    assert (states.grad[sites[0]]<0).all() and (states.grad[sites[1]]>0).all()
    assert float(states.grad.sum().abs())<1e-6
    return True


def freeze():
    from v124_future_noise_medoid.screen import checked as policy_plan, PLAN as POLICY

    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES') and tests()
    archive = read(ORIGINAL)
    assert archive['original_clean_only'] and all(sha(f)==v for f,v in archive['sources'].items())
    antecedent=first.BASE/'verified.json'; verification=read(antecedent)
    slurm_done(verification['job'])
    assert verification['first_actual_inference_step_bitwise'] and not verification['auxiliary_expert_actions']
    receipt=read(first.BASE/'submission.json')
    slurm_done(receipt['audit'])
    by_split={}; samples={}
    for split, rows in archive['rows'].items():
        ids=set()
        for row in rows:
            window=row['window']; ids.add(window['episode_index']);assert window['split']==split
            active=int(row['second_moves']);objects=row['objects']
            assert objects[active]['movement_m']>=.02 and objects[1-active]['movement_m']<=.01
            support(row)
            if split=='train':samples.setdefault(window['task_index'],window)
        by_split[split]=ids
    assert not by_split['train'] & by_split['validation'] and len(samples)==6
    assert len(archive['rows']['validation'])==107 and len(by_split['validation'])==30
    files=(ORIGINAL, POLICY, antecedent, Path(first.__file__), Path(spatial.__file__), Path(__file__), BASE/'audit.py', BASE/'PROBE_GPU.sbatch')
    locked=dict(utc=now(),checkpoint_sha256=policy_plan()['checkpoint_sha256'],labels=str(ORIGINAL),gradients=list(samples.values()),
                original_clean_only=True,validation_support='4 closest disjoint current-wrist tiles per true object',
                source_sha256={str(p):sha(p) for p in files})
    locked['identity_sha256']=digest(locked)
    write(PLAN,locked)


def checked():
    p=read(PLAN);assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['original_clean_only'] and all(sha(p)==h for p,h in p['source_sha256'].items())
    return p


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v124_future_noise_medoid.screen import checked as policy_plan, restore
    from v179_dense_wrist_alignment.qualify import direct_wrist

    device=allocation();assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=checked();base=policy_plan();assert p['checkpoint_sha256']==base['checkpoint_sha256']
    job=os.environ['SLURM_JOB_ID'];out=BASE/f'GPU_{job}';out.mkdir()
    runtime=restore(out/'runtime',base);identity=fingerprint(runtime.model)
    reader=spatial.first_reader(runtime)
    archive=read(p['labels'])['rows']
    data=Windows('validation'); maps=[];runtime.model.eval()
    with torch.no_grad():
        for row in archive['validation']:
            window=row['window'];obs=data.at(window)['current']
            seed=189000+10000*window['episode_index']+window['frame']
            with spatial.capture(reader) as seen:
                runtime.predict_action(obs,seed)
            assert seen['mask']==[True]*4
            maps.append(torch.stack([spatial.wrist_log_distribution(q,k,reader.heads).exp() for
                         q,k in zip(seen['q'],seen['k'],strict=True)]).cpu().numpy())
    data=Windows('train');runtime.train_mode()
    video=[p for p in runtime.e.transformer.parameters() if p.requires_grad]
    query=[p for p in reader.to_q.parameters() if p.requires_grad]
    traces=[]
    for i,window in enumerate(p['gradients']):
        row=next(r for r in archive['train'] if r['window']==window)
        current=data.at(window)['current'];seed=189100+i
        hidden,meta=runtime.action_conditioning_pass(current,seed)
        assert not meta['GT_future_in_condition']
        memory=runtime.memories(hidden,current)
        q,k=first.first_from_noise(runtime,current,memory,seed)
        objective=loss(spatial.wrist_log_distribution(q,k,reader.heads),support(row),int(row['second_moves']))
        gradient,*params=torch.autograd.grad(objective,[memory[0],*video,*query],allow_unused=True)
        direct_wrist(gradient)
        values=[sum(float(g.float().square().sum()) for g in group if g is not None)**.5
                for group in (params[:len(video)],params[len(video):])]
        assert min(values)>0 and np.isfinite(values).all()
        traces.append(dict(window=window,video_lora_norm=values[0],query_lora_norm=values[1],loss=float(objective.detach()),
                           current_wrist_direct=True))
    assert fingerprint(runtime.model)==identity and runtime.teacher is None
    dest=out/'wrist_attention.npy';np.save(dest,np.asarray(maps,dtype=np.float32),allow_pickle=False)
    write(out/'completed.json',dict(utc=now(),job=job,node=device['NodeList'],plan=p['identity_sha256'],
        validation_hash=digest([r['window'] for r in archive['validation']]),map_sha256=sha(dest),
        validation_objects_used_only_after_forward=True,gradients=traces,policy_weights_unchanged=True,policy_updates=0,new_rollouts=0))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('--freeze',action='store_true');args=cli.parse_args();freeze() if args.freeze else run()
