"""Screen and evaluate one fixed DINO-protected current wrist intervention."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v218_proprio_memory_projection.screen import losses
from v365_camera_isolation import development as evaluator
from v390_directional_camera_attention import screen as baseline, readback
from v393_camera_seed_contract.policy import TIMED_POLICY
from v404_dino_protected_atlas import core, study


BASE=Path(__file__).resolve().parent
OUT=BASE/'development'
REGISTRY=OUT/'registry.json'
PLAN=BASE/'plan.json'
ARM='dino_protected_wrist_atlas'
SELECTED=core.ARMS[1]
gallery=baseline.gallery
read=baseline.read
ORIGINAL_FREEZE=evaluator.freeze


def freeze_screen():
    p=study.checked()
    base=baseline.checked()
    assert p['checkpoint']==base['checkpoint']
    paths=(Path(__file__),study.PLAN,baseline.PLAN,*sorted(BASE.glob('*.sbatch')))
    lock={key:base[key] for key in ('checkpoint','fixture','input_hashes','validation','required_clean_successes','clean_tolerance')}
    lock.update(utc=now(),readout=p['readout'],alpha=p['alpha'],rgb_delta=p['rgb_threshold'],
                scope='original held clean action admission, same cases and original native 784 development evaluation',
                policy_updates=0,plus_examples_used_for_fit=0,sources={str(f):sha(f) for f in paths})
    lock['identity_sha256']=digest(lock)
    assert not PLAN.exists()
    write(PLAN,lock)
    print('DINO_ATLAS_CLOSEDLOOP_LOCKED',lock['identity_sha256'],flush=True)


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['policy_updates']==p['plus_examples_used_for_fit']==0
    assert all(sha(path)==h for path,h in p['sources'].items())
    assert study.checked()['readout']==p['readout']
    return p


def execute(runtime, correction, observation, seed, predict):
    changed, edits, _=correction.apply(observation,(SELECTED,))[SELECTED]
    assert changed.image is observation.image and changed.proprio is observation.proprio
    assert changed.instruction==observation.instruction
    prepare=runtime.prepare_current
    observed=[]

    def wrapped(obs,key,*args,**kwargs):
        assert obs is changed and key==seed
        context=prepare(obs,key,*args,**kwargs)
        assert context['seed']==key
        observed.append(key)
        return context

    with patch.object(runtime,'prepare_current',wrapped):
        commands=predict(changed,seed)
    assert observed==[seed]
    return commands,observed[0],int(edits.sum())


class Policy(evaluator.Policy):
    def __init__(self,runtime,arm):
        super().__init__(runtime,arm)
        self.correction=core.AtlasCorrection(checked()['readout'])

    def action(self,current,seed):
        chunk=self.calls
        record=self.dest is not None and not getattr(self,'ipc_preflight_active',False)
        if chunk==0 and record:
            write(self.dest/'camera_recipe.json',self.recipe)
        trace=[]
        previous=self.runtime.predict_action

        def adapted(obs,key):
            assert key==seed+chunk
            actions,video_seed,pixels=execute(self.runtime,self.correction,obs,key,previous)
            trace.append(dict(chunk=chunk,actual_video_seed=video_seed,wrist_pixels_changed=pixels))
            return actions

        with patch.object(self.runtime,'predict_action',adapted):
            value=TIMED_POLICY.action(self,current,seed)
        assert len(trace)==1 and self.calls==chunk+1
        if record:
            with (self.dest/'actual_video_noise_seed.jsonl').open('a') as stream:
                stream.write(json.dumps(trace[0])+'\n')
        return value


@torch.no_grad()
def qualification():
    from v34.evaluate_repair import test_ipc_equivalence
    from v6.data import Windows

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p,s=checked(),gallery.checked()
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rt=baseline.native.restored(out,p,s['source_checkpoint'],s)
    stamp=baseline.FrozenCheckpointFingerprint()
    before=stamp(rt.model)
    assert before==s['source_checkpoint']['fingerprint']
    rt.model.eval().requires_grad_(False)
    correction=core.AtlasCorrection(p['readout'])
    evidence=baseline.observation(p['fixture'])
    assert evidence['hashes']==p['input_hashes']
    current=baseline.CurrentObservation(*(evidence[k] for k in ('external','wrist','proprio','instruction')))
    reference=Path(p['fixture']['metadata']).with_name('actions.npy')
    assert sha(reference)==p['fixture']['executed_action_array_sha256']
    archived=np.load(reference,allow_pickle=False)[:8].copy()
    archived[:,6]=archived[:,6]<0
    np.testing.assert_array_equal(rt.predict_action(current,7),archived)
    ipc=Policy.__new__(Policy)
    ipc.runtime,ipc.correction,ipc.calls,ipc.latencies=rt,correction,0,[]
    ipc.case_id=ipc.dest=None
    result=test_ipc_equivalence(ipc,out)
    assert result['bitwise_equal_physical_actions']
    windows=Windows('validation')
    rows=[]
    for index in p['validation']:
        item=windows.get(index)
        assert item['split']=='validation'
        current=item['current']
        seed=168000+index
        base=rt.predict_action(current,seed)
        candidate,actual,edits=execute(rt,correction,current,seed,rt.predict_action)
        assert actual==seed
        if not edits:
            np.testing.assert_array_equal(base,candidate)
        rows.append(dict(index=index,episode=item['episode_index'],wrist_changed=edits,
                         command_changed=not np.array_equal(base,candidate),
                         base=losses(rt,base,item),candidate=losses(rt,candidate,item)))
        if len(rows)%25==0:
            print('DINO_ATLAS_CLEAN_WINDOWS',len(rows),flush=True)
    assert len(rows)==142 and len({r['episode'] for r in rows})==71 and stamp(rt.model)==before
    write(out/'qualified.json',dict(plan=p['identity_sha256'],rows=rows,native_exact=True,ipc=result,plus_inputs=0,
                                  readout_sha256=sha(p['readout']),policy_updates=0))


def verify(job):
    slurm_done(job)
    p=checked()
    path=BASE/f'GPU_{job}/qualified.json'
    q=read(path)
    assert q['plan']==p['identity_sha256'] and q['native_exact'] and q['ipc']['bitwise_equal_physical_actions']
    assert q['plus_inputs']==q['policy_updates']==0 and q['readout_sha256']==sha(p['readout'])
    assert [r['index'] for r in q['rows']]==p['validation'] and len({r['episode'] for r in q['rows']})==71
    episodes=sorted({r['episode'] for r in q['rows']})
    means={arm:np.mean([np.mean([r[arm] for r in q['rows'] if r['episode']==e],axis=0) for e in episodes],axis=0)
           for arm in ('base','candidate')}
    accepted=bool((means['candidate']<=p['clean_tolerance']*means['base']).all())
    report=dict(job=job,source=str(path),source_sha256=sha(path),clean_windows=142,clean_episodes=71,
                selected={ARM:1.} if accepted else {},episode_mean={k:v.tolist() for k,v in means.items()},
                changed_images=sum(r['wrist_changed']>0 for r in q['rows']),
                changed_actions=sum(r['command_changed'] for r in q['rows']),no_plus_inputs=True,no_model_updates=True)
    write(BASE/'verified.json',report)
    print('DINO_ATLAS_CLEAN_ADMISSION',report,flush=True)


def freeze(job):
    ORIGINAL_FREEZE(job)
    registry=read(REGISTRY)
    registry['candidate_clean_minimum']=checked()['required_clean_successes']
    entry=registry['arms'][ARM]
    target=Path(entry['path'])
    plan=read(target)
    p=checked()
    plan['recipe'].update(wrist_alpha=p['alpha'],minimum_rgb_difference=p['rgb_delta'],
                          frozen_readout=sha(p['readout']),method=SELECTED,
                          video_seed_rule='actual native base plus chunk, logged at prepare_current')
    plan['sources'].update({str(f):sha(f) for f in (Path(__file__),PLAN,study.PLAN,Path(p['readout']))})
    plan['recipe_sha256']=digest(plan['recipe'])
    plan['identity_sha256']=digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    entry['identity_sha256']=plan['identity_sha256']
    write(target,plan)
    registry['identity_sha256']=digest({k:v for k,v in registry.items() if k!='identity_sha256'})
    write(REGISTRY,registry)


def audit():
    if (OUT/'not_run.json').exists():
        return
    registry=read(OUT/'dispatch.json')
    if registry['status']=='candidate_clean_regression':
        write(BASE/'not_run_plus.json',dict(clean_scores=registry['clean_successes'],new_plus_scores=0))
        return
    with TemporaryDirectory() as temp:
        path=Path(temp)/'result.json'
        with patch.multiple(readback,BASE=BASE,ARM=ARM):
            readback.run(path)
        results=read(path)
    assert results['actual_completed']==140 and results['final_summary_sha256']
    active=read(evaluator.endpoint.ANCHOR)
    seeds={r['case_id']:r['policy_seed'] for r in active['rows']}
    for row in results['rows']:
        case=row['case']
        suite='clean' if row['category']=='Clean' else 'plus'
        proof=OUT/ARM/'private_rollouts/rollouts'/suite/case
        trace=[json.loads(line) for line in (proof/'actual_video_noise_seed.jsonl').read_text().splitlines()]
        steps=np.load(proof/'actions.npy',mmap_mode='r',allow_pickle=False).shape[0]
        assert len(trace)==(steps+7)//8
        assert all(x['chunk']==i and x['actual_video_seed']==seeds[case]+i and 0<=x['wrist_pixels_changed']<=256**2
                   for i,x in enumerate(trace))
        row.update(actual_seeds_verified=len(trace),edited_chunks=sum(x['wrist_pixels_changed']>0 for x in trace))
    write(BASE/'verified_direct.json',results)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    stages=cli.add_subparsers(dest='stage',required=True)
    for step in ('freeze_screen','qualification','audit'):
        stages.add_parser(step)
    for step in ('verify','dispatch'):
        stages.add_parser(step).add_argument('job')
    score=stages.add_parser('score')
    score.add_argument('arm',choices=(ARM,))
    score.add_argument('shard',type=int)
    args=vars(cli.parse_args())
    command=args.pop('stage')
    with patch.multiple(evaluator,BASE=BASE,OUT=OUT,REGISTRY=REGISTRY,screen=sys.modules[__name__],Policy=Policy,freeze=freeze):
        {'freeze_screen':freeze_screen,'qualification':qualification,'verify':verify,'dispatch':evaluator.dispatch,
         'score':evaluator.score,'audit':audit}[command](**args)
