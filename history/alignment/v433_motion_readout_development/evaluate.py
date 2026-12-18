"""Paired direct comparison of causal motion, shifted cues, and archived v398."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v426_periodic_context_guard.screen import array_hash
from v430_late_spectrum_routing import evaluate as baseline
from v432_causal_motion_attention import motion, probe, reader


BASE = Path(__file__).resolve().parent
OUT = BASE / 'development'
ARMS = ('causal_motion', 'shifted_motion')
ANCHOR = baseline.REFERENCE
read = probe.read


def path(arm):
    assert arm in ARMS
    return OUT / arm / 'plan.json'


def freeze():
    main = probe.checked()
    backgrounds = probe.BASE / 'verified.json'
    held = probe.BASE / 'held_verified.json'
    result = read(backgrounds)
    assert result['plan'] == main['identity_sha256'] and len(result['rows']) == 48
    assert result['summary']['64']['motion_beats_shift_xyz'] == 17
    actual = read(held)
    assert len(actual['rows']) == 142 and sha(actual['source']) == actual['source_sha256']
    history = read(ANCHOR / 'plan.json')
    historic = baseline.proof_rows()
    assert history['cases'] == [x['case_id'] for x in historic] and len(historic) == 140
    assert sum(r['success'] for r in historic if r['suite']=='plus') == 73
    old = baseline.OLD
    files = (Path(__file__), *sorted(BASE.glob('*.sbatch')), ANCHOR/'plan.json', old/'gate.py', old/'fit_plan.json',
             old/'calibration.json', old/'signatures.npz', old/'development.py', Path(baseline.__file__),
             probe.PLAN, backgrounds, held, motion.BANK, Path(motion.__file__), Path(reader.__file__),
             *(ANCHOR/f'verified_shard{i}.json' for i in range(7)))
    sources = {str(f):sha(f) for f in files}
    for arm in ARMS:
        p = {k:history[k] for k in ('point','cases','protocol','replan_steps','renderer','clean_fixture')}
        p.update(utc=now(),arm=arm,history_lag=motion.BLOCK,odds_cap=1.5,
                 baseline='v398 original texture route and frozen weights',
                 development_only=True,formal_cases=0,fitting_plus_inputs=0,new_optimizer_updates=0,shared_writes=0,
                 sources=sources)
        p['identity_sha256']=digest(p)
        target=path(arm)
        target.parent.mkdir(parents=True,exist_ok=True)
        assert not target.exists()
        write(target,p)
        print('MOTION_READOUT_DIRECT_LOCKED',arm,p['identity_sha256'],flush=True)


def serve(arm,shard,job=None):
    import torch
    from v166_clean_object_motion_readout.probe import slurm_done
    from v398_texture_rank_routing import development as texture

    prior,timed=texture.evaluator.prior,texture.TIMED_POLICY
    engine=prior.endpoint.RUNNER

    class Policy(timed):
        def __init__(self,runtime,name):
            super().__init__(runtime,name)
            self.kind=name
            for key,parameter in runtime.model.named_parameters():
                if key in runtime.pair_names:
                    parameter.requires_grad_(True)
            with torch.no_grad():
                self.pair=texture.mix.PairedMemory(runtime,texture.mix.checked())
            self.route=texture.gate.Gate()
            self.tracker=motion.Motion()
            self.previous=None

        def reset(self):
            self.previous=None
            return super().reset()

        @torch.no_grad()
        def action(self,current,seed):
            if getattr(self,'ipc_preflight_active',False):
                return timed.action(self,current,seed)
            chunk=self.calls
            pixels=current.image
            if chunk==0:
                assert self.previous is None
                donor,score=self.route.decide(pixels,current.instruction)
                self.choice='donor' if donor else 'anchor'
                write(self.dest/'episode_route.json',dict(mode=self.choice,score=score,first_observation_only=True))
                weights=np.zeros((14,14),dtype=np.float32)
                past_sha=None
                past_step=None
                veto=False
            else:
                past_step,old,past_sha=self.previous
                assert past_step==(chunk-1)*motion.BLOCK and past_sha==array_hash(old)
                weights,veto=self.tracker.compute(current.instruction,old,pixels)
                if self.kind=='shifted_motion':
                    weights=motion.shifted(weights)
            bias=torch.from_numpy(weights.ravel().copy()).cuda()
            predict=self.runtime.predict_action
            actual_seed=[]

            def routed(observation,key):
                assert observation is current and key==seed+chunk
                with reader.applied(self.runtime,bias) as calls:
                    value,active_seed=texture.execute(self.runtime,self.pair,current,key,self.choice,predict)
                assert len(calls)==(32 if weights.any() else 0)
                actual_seed.append(active_seed)
                return value

            with patch.object(self.runtime,'predict_action',routed):
                result=timed.action(self,current,seed)
            assert actual_seed==[seed+chunk] and self.calls==chunk+1
            stamp=array_hash(pixels)
            self.previous=(chunk*motion.BLOCK,pixels.copy(),stamp)
            trace=dict(chunk=chunk,seed=actual_seed[0],choice=self.choice,past_step=past_step,past_sha=past_sha,
                       current_sha=stamp,veto=veto,cells=int(np.count_nonzero(weights)))
            with (self.dest/'motion_trace.jsonl').open('a') as f:
                f.write(json.dumps(trace)+'\n')
            return result

    with patch.multiple(prior,BASE=BASE,OUT=OUT,ARMS=ARMS,Policy=Policy):
        if job is None:
            prior.score(arm,shard)
        else:
            slurm_done(job)
            with prior.evaluator(arm):
                p,protocol=engine.checked()
                engine.audit(shard,job,p,protocol)


def compare(clean_only):
    ref={r['case_id']:r for r in baseline.proof_rows()}
    rows,blocks=[],0
    for arm in ARMS:
        plan=read(path(arm))
        for shard in range(1 if clean_only else 7):
            packet=read(OUT/arm/f'verified_shard{shard}.json')
            assert packet['eval_plan_sha256']==plan['identity_sha256']
            assert [r['case_id'] for r in packet['rows']]==plan['cases'][20*shard:20*(shard+1)]
            for row in packet['rows']:
                case=row['case_id']
                control=ref[case]
                assert all(row[k]==control[k] for k in ('checkpoint_sha256','protocol_sha256','task_index','category','policy_seed','init_state_id'))
                current,original=(Path(r['metadata']).parent for r in (row,control))
                guards=[read(dir_/'canonical_start_guard.json') for dir_ in (current,original)]
                assert all(r['passed'] for r in guards) and guards[0]['actual']==guards[1]['actual']
                route=read(current/'episode_route.json')
                assert route==read(original/'episode_route.json')
                assert sha(current/'actions.npy')==row['executed_action_array_sha256']
                commands,reference=(np.load(dir_/'actions.npy',allow_pickle=False) for dir_ in (current,original))
                cues,actions=([json.loads(line) for line in (current/f).read_text().splitlines()]
                              for f in ('motion_trace.jsonl','action_trace.jsonl'))
                assert cues[0]['current_sha']==guards[0]['actual']['image_sha256']
                assert len(cues)==len(actions)==(len(commands)+7)//8
                for i,(cue,action) in enumerate(zip(cues,actions,strict=True)):
                    assert cue['chunk']==action['chunk']==i and cue['seed']==row['policy_seed']+i
                    assert len(cue['current_sha'])==64 and cue['choice']==route['mode']
                    if i:
                        assert (cue['past_step'],cue['past_sha'])==(8*(i-1),cues[i-1]['current_sha'])
                    else:
                        assert cue['past_step'] is None and cue['past_sha'] is None and cue['cells']==0
                    assert 0<=cue['cells']<=196 and not (cue['veto'] and cue['cells'])
                    sent=commands[8*i:8*(i+1)].copy()
                    sent[:,6]=sent[:,6]<0
                    if len(sent)==8:
                        assert array_hash(sent)==action['action_sha256']
                        blocks+=1
                first=next((8*c['chunk'] for c in cues if c['cells']),None)
                if first is None:
                    np.testing.assert_array_equal(commands,reference)
                    assert row['success']==control['success']
                else:
                    assert 8<=first<min(len(commands),len(reference))
                    np.testing.assert_array_equal(commands[:first],reference[:first])
                rows.append(dict(case=case,arm=arm,category=row['category'],task=row['task_index'],
                                 success=bool(row['success']),v398=bool(control['success']),first_attention_edit=first,
                                 blocks_active=sum(bool(c['cells']) for c in cues),vetoes=sum(c['veto'] for c in cues),
                                 action_changed=not np.array_equal(commands,reference),metadata=row['metadata']))
    counts=defaultdict(dict)
    for arm in ARMS:
        for group in ('Clean','Plus','Background Textures','Light Conditions','Sensor Noise'):
            subset=[r for r in rows if r['arm']==arm and (r['category']==group or (group=='Plus' and r['category']!='Clean'))]
            if subset:
                counts[group][arm]=dict(cases=len(subset),candidate=sum(r['success'] for r in subset),
                                        v398=sum(r['v398'] for r in subset),actually_changed=sum(r['action_changed'] for r in subset),
                                        gains=[r['case'] for r in subset if r['success'] and not r['v398']],
                                        losses=[r['case'] for r in subset if r['v398'] and not r['success']])
    expected=40 if clean_only else 280
    assert len(rows)==expected
    target=BASE/f'verified_{expected:03d}.json'
    assert not target.exists()
    write(target,dict(rows=rows,results=counts,full_action_blocks_verified=blocks,
                      causal_history_verified=True,new_optimizer_updates=0))
    print('MOTION_READOUT_DEVELOPMENT_VERIFIED',counts,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    modes=cli.add_subparsers(dest='stage',required=True)
    modes.add_parser('freeze')
    verify=modes.add_parser('compare')
    verify.add_argument('--clean-only',action='store_true')
    for mode in ('score','audit'):
        sub=modes.add_parser(mode)
        sub.add_argument('arm',choices=ARMS)
        sub.add_argument('shard',type=int)
        if mode=='audit':
            sub.add_argument('job')
    args=vars(cli.parse_args())
    {'freeze':freeze,'score':serve,'audit':serve,'compare':compare}[args.pop('stage')](**args)
