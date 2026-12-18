"""Apply RGB atlas correction only while the prior issued commands indicate open."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v405_dino_atlas_closedloop import evaluate as engine
from v406_texture_activated_wrist_atlas import development as activation


BASE = Path(__file__).resolve().parent
OUT = BASE / 'development'
PLAN = BASE / 'plan.json'
REGISTRY = OUT / 'registry.json'
ARM = 'open_phase_wrist_atlas'
SUSTAIN = 4
BLOCK = 8
ORIGINAL_POLICY = engine.Policy
PHY = BASE.parent/'v408_gated_atlas_failure_stages/verified.json'
read = engine.read


@dataclass
class Phase:
    closed: bool = False
    last_closed: bool = False
    count: int = SUSTAIN

    def advance(self, closed_commands):
        for command in closed_commands:
            is_closed = bool(command)
            if is_closed == self.last_closed:
                self.count = min(SUSTAIN,self.count+1)
            else:
                self.last_closed, self.count = is_closed, 1
            if self.count == SUSTAIN:
                self.closed = is_closed


def fixture():
    phase = Phase()
    phase.advance([True]*2)
    assert not phase.closed
    phase.advance([True]*2)
    assert phase.closed
    phase.advance([False,True,False,False,False])
    assert phase.closed
    phase.advance([False])
    assert not phase.closed


class Policy(ORIGINAL_POLICY):
    def action(self,current,seed):
        chunk = self.calls
        if chunk == 0:
            self.phase = Phase()
        closed = self.phase.closed
        record = self.dest is not None and not getattr(self,'ipc_preflight_active',False)
        if chunk == 0 and record:
            write(self.dest/'camera_recipe.json',self.recipe)
        predict, observed = self.runtime.predict_action, []

        def adapted(obs,key):
            assert key == seed + chunk
            if closed:
                prepare = self.runtime.prepare_current
                def native(value,actual,*args,**kwargs):
                    assert value is obs and actual == key
                    out = prepare(value,actual,*args,**kwargs)
                    assert out['seed'] == key
                    observed.append((key,0))
                    return out
                with patch.object(self.runtime,'prepare_current',native):
                    return predict(obs,key)
            action,actual,edits = engine.execute(self.runtime,self.correction,obs,key,predict)
            observed.append((actual,edits))
            return action

        with torch.no_grad(),patch.object(self.runtime,'predict_action',adapted):
            result = engine.TIMED_POLICY.action(self,current,seed)
        assert self.calls == chunk+1 and len(observed)==1 and result.shape[0]>=BLOCK
        # Before the next replan the simulator executes the 8 issued commands.
        # An early stop never consumes this state again.
        self.phase.advance(result[:BLOCK,6] < .5)
        actual,edited = observed[0]
        if record:
            with (self.dest/'actual_video_noise_seed.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(chunk=chunk,actual_video_seed=actual,wrist_pixels_changed=edited,
                                             previous_sustained_closed=closed))+'\n')
        return result


def freeze_screen(job):
    fixture()
    slurm_done(job)
    p0=read(activation.PLAN)
    stage=read(PHY)
    assert len(stage['rows'])==40 and stage['training_updates']==stage['new_rollouts']==0
    prior=activation.BASE/'verified.json'
    q=read(prior)
    assert q['plan']==p0['identity_sha256'] and q['clean_activation_count']==0
    clean=Path(q['source'])
    assert sha(clean)==q['source_sha256']
    measures=read(clean)['rows']
    assert len(measures)==142 and all(not r['active'] and r['base']==r['gated_action_loss'] for r in measures)
    assert q['clean_episodes']==71 and q['no_plus_inputs'] and q['no_model_updates']
    p={k:p0[k] for k in ('checkpoint','fixture','input_hashes','validation','required_clean_successes',
                         'clean_tolerance','readout','alpha','rgb_delta','training_only_cutoff')}
    files=(Path(__file__),*sorted(BASE.glob('*.sbatch')),activation.PLAN,prior,clean,PHY)
    p.update(utc=now(),policy_updates=0,plus_examples_used_for_fit=0,command_run=SUSTAIN,
             algorithm='disable wrist image correction when four consecutive previously issued gripper commands are closed; four open commands resume eligibility',
             sources={str(f):sha(f) for f in files})
    p['identity_sha256']=digest(p)
    assert not PLAN.exists()
    write(PLAN,p)
    write(BASE/'verified.json',dict(plan=p['identity_sha256'],job=job,source=str(clean),source_sha256=sha(clean),
                 clean_windows=142,clean_episodes=71,no_plus_inputs=True,no_model_updates=True,selected={ARM:1.}))
    print('GRIPPER_PHASE_ATLAS_LOCKED',p['identity_sha256'],flush=True)


def freeze(job):
    engine.freeze(job)
    reg=read(REGISTRY)
    entry=reg['arms'][ARM]
    path=Path(entry['path'])
    plan=read(path)
    plan['recipe'].update(training_only_cutoff=engine.checked()['training_only_cutoff'],
                          sustained_gripper_command_count=SUSTAIN,activation='only when previous command phase is open')
    plan['recipe_sha256']=digest(plan['recipe'])
    plan['identity_sha256']=digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    entry['identity_sha256']=plan['identity_sha256']
    write(path,plan)
    reg['identity_sha256']=digest({k:v for k,v in reg.items() if k!='identity_sha256'})
    write(REGISTRY,reg)


def audit():
    engine.audit()
    direct=BASE/'verified_direct.json'
    if not direct.exists():
        return
    data=read(direct)
    native={r['case_id']:r for r in read(engine.evaluator.endpoint.ANCHOR)['rows']}
    total=0
    for row in data['rows']:
        case=row['case']
        folder=OUT/ARM/'private_rollouts/rollouts'/native[case]['suite']/case
        commands=np.load(folder/'actions.npy',allow_pickle=False)
        phase=Phase()
        trace=[json.loads(x) for x in (folder/'actual_video_noise_seed.jsonl').read_text().splitlines()]
        assert len(trace)==row['actual_seeds_verified']
        for i,item in enumerate(trace):
            assert item['previous_sustained_closed']==phase.closed
            if phase.closed:
                assert item['wrist_pixels_changed']==0
                total+=1
            phase.advance(commands[i*BLOCK:(i+1)*BLOCK,6]>0)
        if not row['edited_chunks']:
            assert not row['entire_action_array_changed']
    write(BASE/'verified_phase.json',dict(utc=now(),verified_cases=len(data['rows']),closed_native_chunks=total,
             direct=str(direct),source_sha256=sha(direct)))


def archived_opportunity():
    data=read(PHY)
    root=activation.OUT/activation.ARM/'private_rollouts/rollouts/plus'
    rows=[]
    for row in data['rows']:
        case=row['case']
        directory=root/case
        commands=np.load(directory/'actions.npy',allow_pickle=False)
        trace=[json.loads(line) for line in (directory/'actual_video_noise_seed.jsonl').read_text().splitlines()]
        assert len(trace)==(len(commands)+BLOCK-1)//BLOCK
        phase=Phase()
        before_edits=0
        after_edits=0
        suppressed_before=0
        suppressed_after=0
        move=row['atlas']['first_move_2cm']
        for i,item in enumerate(trace):
            if item['wrist_pixels_changed']:
                if move is not None and i*BLOCK>=move:
                    after_edits+=1
                    suppressed_after+=phase.closed
                else:
                    before_edits+=1
                    suppressed_before+=phase.closed
            phase.advance(commands[i*BLOCK:(i+1)*BLOCK,6]>0)
        rows.append(dict(case=case,outcomes=[row['baseline']['success'],row['atlas']['success']],before_edits=before_edits,
                         after_edits=after_edits,previously_closed_before=suppressed_before,previously_closed_after=suppressed_after))
    out=BASE/'archived_opportunity.json'
    assert not out.exists()
    write(out,dict(verified_stages_sha256=sha(PHY),scored_rollouts=0,rows=rows,causal_state_on_original_actions=True))
    print('ARCHIVED_PHASE_OPPORTUNITY',[x for x in rows if x['outcomes'][0]!=x['outcomes'][1]],flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='stage',required=True)
    for key in ('freeze_screen','dispatch'):
        sub.add_parser(key).add_argument('job')
    sub.add_parser('audit')
    sub.add_parser('archived_opportunity')
    score=sub.add_parser('score')
    score.add_argument('arm',choices=(ARM,))
    score.add_argument('shard',type=int)
    args=vars(cli.parse_args())
    stage=args.pop('stage')
    with (patch.multiple(engine,BASE=BASE,OUT=OUT,PLAN=PLAN,REGISTRY=REGISTRY,ARM=ARM),
          patch.object(engine,'RUN_ARMS',(ARM,),create=True),patch.object(engine,'FRACTIONS',(1.,),create=True),
          patch.multiple(engine.evaluator,BASE=BASE,OUT=OUT,REGISTRY=REGISTRY,screen=engine,Policy=Policy,freeze=freeze),
          patch.object(engine.core,'AtlasCorrection',activation.GatedCorrection)):
        {'freeze_screen':freeze_screen,'dispatch':engine.evaluator.dispatch,'score':engine.evaluator.score,
         'audit':audit,'archived_opportunity':archived_opportunity}[stage](**args)
