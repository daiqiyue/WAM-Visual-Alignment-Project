"""Evaluate the same fixed wrist correction with an original-clean activation gate."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v404_dino_protected_atlas import core, study
from v405_dino_atlas_closedloop import evaluate as engine

from .calibrate import BASE, MARGIN, METHOD


OUT=BASE/'development'
PLAN=BASE/'plan.json'
REGISTRY=OUT/'registry.json'
ARM='texture_activated_wrist_atlas'
ORIGINAL=core.AtlasCorrection
PREVIOUS=Path(engine.__file__).resolve().parent


def threshold_result(commit):
    original=study.read(commit/'plan.json')
    readout=study.read(commit/'completed.json')
    assert original['identity_sha256']==digest({k:v for k,v in original.items() if k!='identity_sha256'})==readout['plan']
    assert original['pixel_margin']==MARGIN and original['plus_inputs']==original['policy_updates']==0
    assert readout['original_clean_only'] and readout['plus_inputs']==readout['policy_updates']==0
    assert [[r['episode'],r['frame']] for r in readout['rows']]==original['frames']
    assert len(readout['rows'])==1353 and len({r['episode'] for r in readout['rows']})==277
    assert all(sha(file)==h for file,h in original['sources'].items())
    dataset=study.read(study.fit.depth.geometry.CLEAN)
    train={row['episode_index'] for row in dataset['episodes'] if row['split']=='train'}
    assert {r['episode'] for r in readout['rows']} <= train
    counts=[r['changed'] for r in readout['rows']]
    assert readout['cutoff']==max(counts)+MARGIN
    return readout['cutoff']


class GatedCorrection(ORIGINAL):
    def __init__(self,readout):
        super().__init__(readout)
        self.cutoff=engine.checked()['training_only_cutoff']

    def apply(self,obs,arms=(METHOD,)):
        assert arms==(METHOD,)
        after=super().apply(obs,arms)
        corrected,pixels,foreground=after[METHOD]
        if pixels.sum()<=self.cutoff:
            return {METHOD:(obs,np.zeros_like(pixels),foreground)}
        return after


def freeze_screen(job,previous_job):
    slurm_done(job)
    slurm_done(previous_job)
    cache=BASE/f'GPU_{job}'
    cutoff=threshold_result(cache)
    before=study.read(PREVIOUS/'plan.json')
    prior=PREVIOUS/f'GPU_{previous_job}'/'qualified.json'
    q=study.read(prior)
    assert q['plan']==before['identity_sha256'] and q['native_exact'] and q['ipc']['bitwise_equal_physical_actions']
    assert q['policy_updates']==q['plus_inputs']==0 and q['readout_sha256']==sha(before['readout'])
    assert [r['index'] for r in q['rows']]==before['validation']
    assert before['readout']==study.checked()['readout']
    p={k:before[k] for k in ('checkpoint','fixture','input_hashes','validation','required_clean_successes','clean_tolerance','readout','alpha','rgb_delta')}
    inputs=(Path(__file__),BASE/'calibrate.py',*sorted(BASE.glob('*.sbatch')),prior,PREVIOUS/'plan.json',
            study.PLAN,cache/'plan.json',cache/'completed.json')
    p.update(utc=now(),training_only_cutoff=cutoff,policy_updates=0,plus_examples_used_for_fit=0,
             arm=ARM,training_gate_rule='maximum training image edits plus 2 percent; suppress at or below cutoff',
             sources={str(f):sha(f) for f in inputs})
    p['identity_sha256']=digest(p)
    assert not PLAN.exists()
    write(PLAN,p)
    results=[]
    for r in q['rows']:
        active=r['wrist_changed']>cutoff
        results.append(dict(r,active=active,gated_action_loss=r['candidate'] if active else r['base']))
    eps=sorted({r['episode'] for r in results})
    assert len(eps)==71 and len(results)==142
    means={column:np.mean([np.mean([r[column] for r in results if r['episode']==e],axis=0) for e in eps],axis=0)
           for column in ('base','gated_action_loss')}
    selected=bool((means['gated_action_loss']<=p['clean_tolerance']*means['base']).all())
    detail=BASE/'clean_action_readback.json'
    write(detail,dict(plan=p['identity_sha256'],original_for_disabled=True,already_measured_actions=True,
                no_plus_inputs=True,rows=results))
    proof=dict(plan=p['identity_sha256'],job=job,source=str(detail),source_sha256=sha(detail),
               clean_windows=142,clean_episodes=71,no_plus_inputs=True,no_model_updates=True,
               clean_activation_count=sum(r['active'] for r in results),mean={k:v.tolist() for k,v in means.items()},
               selected={ARM:1.} if selected else {})
    write(BASE/'verified.json',proof)
    print('GATED_ATLAS_CLEAN_LOCKED',proof,flush=True)


def freeze(job):
    engine.freeze(job)
    registry=study.read(REGISTRY)
    entry=registry['arms'][ARM]
    target=Path(entry['path'])
    plan=study.read(target)
    plan['recipe'].update(training_only_cutoff=engine.checked()['training_only_cutoff'],
                          adaptation='dino_atlas_only_when_detected_diff_exceeds_clean_envelope')
    plan['recipe_sha256']=digest(plan['recipe'])
    plan['identity_sha256']=digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    entry['identity_sha256']=plan['identity_sha256']
    write(target,plan)
    registry['identity_sha256']=digest({k:v for k,v in registry.items() if k!='identity_sha256'})
    write(REGISTRY,registry)


def dispatch(job):
    OUT.mkdir(exist_ok=True)
    assert study.read(BASE/'verified.json')['plan']==engine.checked()['identity_sha256']
    engine.evaluator.dispatch(job)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    lock=sub.add_parser('freeze_screen')
    lock.add_argument('job')
    lock.add_argument('previous_job')
    sub.add_parser('dispatch').add_argument('job')
    sub.add_parser('audit')
    scoring=sub.add_parser('score')
    scoring.add_argument('arm',choices=(ARM,))
    scoring.add_argument('shard',type=int)
    args=vars(parser.parse_args())
    command=args.pop('command')
    with (patch.multiple(engine,BASE=BASE,OUT=OUT,PLAN=PLAN,REGISTRY=REGISTRY,ARM=ARM),
          patch.object(engine,'RUN_ARMS',(ARM,),create=True),patch.object(engine,'FRACTIONS',(1.,),create=True),
          patch.multiple(engine.evaluator,BASE=BASE,OUT=OUT,REGISTRY=REGISTRY,screen=engine,
                         Policy=engine.Policy,freeze=freeze),patch.object(core,'AtlasCorrection',GatedCorrection)):
        {'freeze_screen':freeze_screen,'dispatch':dispatch,'score':engine.evaluator.score,'audit':engine.audit}[command](**args)
