"""Evaluate local wrist-memory correction with the unchanged clean activation gate."""

from argparse import ArgumentParser
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v405_dino_atlas_closedloop import evaluate as engine
from v406_texture_activated_wrist_atlas import development as activation
from v407_wrist_atlas_memory_partition import study


BASE=Path(__file__).resolve().parent
OUT=BASE/'development'
PLAN=BASE/'plan.json'
REGISTRY=OUT/'registry.json'
ARM='gated_local_wrist_memory'
METHOD='edited_background'
read=study.read
ORIGINAL_POLICY=engine.Policy
NATIVE=study.NATIVE.regional


def freeze_screen(job):
    slurm_done(job)
    source=study.BASE/'verified.json'
    action_study=read(source)
    study_plan=study.checked()
    assert action_study['plan']==study_plan['identity_sha256'] and action_study['pairs']==80
    assert action_study['policy_updates']==action_study['new_rollouts']==0
    prior=read(activation.PLAN)
    gate=read(activation.BASE/'verified.json')
    clean=Path(gate['source'])
    assert gate['plan']==prior['identity_sha256'] and sha(clean)==gate['source_sha256']
    assert gate['clean_activation_count']==0 and gate['clean_windows']==142 and gate['clean_episodes']==71
    rows=read(clean)['rows']
    assert len(rows)==142 and all(not r['active'] and r['gated_action_loss']==r['base'] for r in rows)
    assert prior['training_only_cutoff']==study_plan['cutoff']
    assert all(prior[k]==study_plan[k] for k in ('checkpoint','readout'))
    p={k:prior[k] for k in ('checkpoint','fixture','input_hashes','validation','required_clean_successes',
         'clean_tolerance','readout','alpha','rgb_delta','training_only_cutoff')}
    files=(Path(__file__),*sorted(BASE.glob('*.sbatch')),activation.PLAN,activation.BASE/'verified.json',clean,study.PLAN,source)
    p.update(utc=now(),method=METHOD,policy_updates=0,plus_examples_used_for_fit=0,
             sources={str(f):sha(f) for f in files})
    p['identity_sha256']=digest(p)
    assert not PLAN.exists()
    write(PLAN,p)
    write(BASE/'verified.json',dict(plan=p['identity_sha256'],job=job,source=str(clean),source_sha256=sha(clean),
                clean_windows=142,clean_episodes=71,clean_activation_count=0,selected={ARM:1.},
                no_plus_inputs=True,no_model_updates=True,exact_original_action_for_inactive_gate=True))
    print('GATED_LOCAL_WRIST_CLEAN_LOCKED',p['identity_sha256'],flush=True)


def execute(rt,correction,obs,seed,predict):
    corrected,edits,protected=correction.apply(obs,(activation.METHOD,))[activation.METHOD]
    prepare=rt.prepare_current
    observed=[]

    def record(current,key,*args,**kwargs):
        assert key==seed and (current is obs or current is corrected)
        aux=prepare(current,key,*args,**kwargs)
        assert aux['seed']==seed
        observed.append(seed)
        return aux

    count=int(edits.sum())
    with patch.object(rt,'prepare_current',record):
        if count:
            raw=NATIVE.memory(rt,obs,seed)
            replacement=NATIVE.memory(rt,corrected,seed)
            alpha=study.coefficients(edits,protected)[METHOD]
            action=NATIVE.action(rt,obs,seed,study.memory_mix(raw,replacement,alpha))
        else:
            assert corrected is obs
            action=predict(obs,seed)
    assert observed==[seed]*(2 if count else 1)
    return action,dict(actual_video_seed=seed,video_conditioning_seeds=observed,wrist_pixels_changed=count)


class Policy(ORIGINAL_POLICY):
    def action(self,current,seed):
        chunk=self.calls
        record=self.dest is not None and not getattr(self,'ipc_preflight_active',False)
        if chunk==0 and record:
            write(self.dest/'camera_recipe.json',self.recipe)
        trace=[]
        predict=self.runtime.predict_action

        def adapted(obs,key):
            assert key==seed+chunk
            with patch.object(self.runtime,'predict_action',predict):
                output,proof=execute(self.runtime,self.correction,obs,key,predict)
            trace.append(dict(chunk=chunk,**proof))
            return output

        with torch.no_grad(),patch.object(self.runtime,'predict_action',adapted):
            actions=engine.TIMED_POLICY.action(self,current,seed)
        assert len(trace)==1 and self.calls==chunk+1
        if record:
            with (self.dest/'actual_video_noise_seed.jsonl').open('a') as stream:
                stream.write(json.dumps(trace[0])+'\n')
        return actions


def freeze(job):
    engine.freeze(job)
    registry=read(REGISTRY)
    record=registry['arms'][ARM]
    target=Path(record['path'])
    plan=read(target)
    plan['recipe'].update(method=METHOD,training_only_cutoff=engine.checked()['training_only_cutoff'],
                          memory_slot='current wrist; alpha is the edited pixel fraction outside protection',
                          same_video_seed_for_original_and_corrected=True)
    plan['sources'][str(Path(__file__))]=sha(Path(__file__))
    plan['recipe_sha256']=digest(plan['recipe'])
    plan['identity_sha256']=digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    record['identity_sha256']=plan['identity_sha256']
    write(target,plan)
    registry['identity_sha256']=digest({k:v for k,v in registry.items() if k!='identity_sha256'})
    write(REGISTRY,registry)


def audit():
    engine.audit()
    result=BASE/'verified_direct.json'
    if not result.exists():
        return
    data=read(result)
    native={r['case_id']:r for r in read(engine.evaluator.endpoint.ANCHOR)['rows']}
    conditionings=0
    for row in data['rows']:
        original=native[row['case']]
        folder=OUT/ARM/'private_rollouts/rollouts'/original['suite']/row['case']
        trace=[json.loads(line) for line in (folder/'actual_video_noise_seed.jsonl').read_text().splitlines()]
        assert len(trace)==row['actual_seeds_verified']
        for index,line in enumerate(trace):
            assert line['video_conditioning_seeds']==[original['policy_seed']+index]*(2 if line['wrist_pixels_changed'] else 1)
            conditionings+=len(line['video_conditioning_seeds'])
        if not row['edited_chunks']:
            assert not row['entire_action_array_changed']
    write(BASE/'verified_double_conditioning.json',dict(utc=now(),trials=len(data['rows']),
         checked_video_conditioning_calls=conditionings,source=str(result),sha256=sha(result)))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    steps=cli.add_subparsers(dest='stage',required=True)
    for key in ('freeze_screen','dispatch'):
        steps.add_parser(key).add_argument('job')
    steps.add_parser('audit')
    score=steps.add_parser('score')
    score.add_argument('arm',choices=(ARM,))
    score.add_argument('shard',type=int)
    args=vars(cli.parse_args())
    command=args.pop('stage')
    with (patch.multiple(engine,BASE=BASE,OUT=OUT,PLAN=PLAN,REGISTRY=REGISTRY,ARM=ARM),
          patch.object(engine,'RUN_ARMS',(ARM,),create=True),patch.object(engine,'FRACTIONS',(1.,),create=True),
          patch.multiple(engine.evaluator,BASE=BASE,OUT=OUT,REGISTRY=REGISTRY,screen=engine,
                         Policy=Policy,freeze=freeze),patch.object(engine.core,'AtlasCorrection',activation.GatedCorrection)):
        {'freeze_screen':freeze_screen,'dispatch':engine.evaluator.dispatch,'score':engine.evaluator.score,'audit':audit}[command](**args)
