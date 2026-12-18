"""Compare one fresh observation immediately before or after a planned grasp."""

from argparse import ArgumentParser
from functools import partial
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import numpy as np

from v33.common import digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v420_four_step_feedback import evaluate as base


ROOT=Path(__file__).resolve().parent
PLAN=ROOT/'plan.json'
ARMS=('before_grasp','after_grasp')
NODES=('compute-node','compute-node','compute-node')
READ=base.read
WIDTH=8
HARD=ROOT.parent/'v445_archived_policy_coverage/completed.json'
OLD=ROOT.parent/'v289_observation_refresh/closed_loop/verified.json'
NATIVE=ROOT.parent/'v184_query_free_wrist_policy/development/summary.json'


class Schedule:
    """Keep the native observation clock, splitting only the first eligible closing block."""

    def __init__(self, arm):
        assert arm in ARMS
        self.arm=arm
        self.step=0
        self.started_closing=False
        self.split=False

    def plan(self, close):
        assert close.shape==(WIDTH,) and close.dtype==bool
        remaining=WIDTH-self.step%WIDTH
        transitions=np.flatnonzero(close)
        eligible=(remaining==WIDTH and not self.split and not self.started_closing
                  and len(transitions)>0 and 0 < transitions[0] <=5)
        split_index=int(transitions[0]) if eligible else None
        if split_index is not None and close[split_index:split_index+3].all():
            offer=split_index + int(self.arm==ARMS[1])
            self.split=True
            reason='grasp_split'
        else:
            offer=remaining
            reason='extra_observation' if remaining!=WIDTH else 'native'
        self.started_closing |= bool(close[:offer].any())
        self.step+=offer
        return offer,reason


def variable_source(source, suite):
    """Replace only the fixed-eight scheduling arithmetic inside the original renderer."""
    if suite=='clean':
        edits=(('chunk=None','chunk=None\n        next_replan=0'),
               ('if step%adapter.replan_steps==0:', 'if step==next_replan:'),
               ('chunk=adapter.action(current,initialization_seed)', 
                'chunk=adapter.action(current,initialization_seed)\n                next_replan=step+len(chunk)'),
               ('chunk[step%adapter.replan_steps]', 'chunk[step-next_replan+len(chunk)]'))
    else:
        edits=(('for step in range(520):','next_replan=0\n        for step in range(520):'),
               ('if step%8==0:', 'if step==next_replan:'),
               ("chunk=policy.action(CurrentObservation(image,wrist,state,instruction),spec['policy_seed'])",
                "chunk=policy.action(CurrentObservation(image,wrist,state,instruction),spec['policy_seed'])\n                next_replan=step+len(chunk)"),
               ('chunk[step%8]', 'chunk[step-next_replan+len(chunk)]'))
    for a,b in edits:
        assert source.count(a)==1,(suite,a)
        source=source.replace(a,b)
    return source


def fixture():
    closed=lambda a:np.asarray(a,dtype=bool)
    for arm in ARMS:
        clock=Schedule(arm)
        assert clock.plan(closed([0]*8))==(8,'native')
        offered=3+int(arm==ARMS[1])
        assert clock.plan(closed([0,0,0,1,1,1,0,0]))==(offered,'grasp_split')
        assert clock.step==8+offered
        assert clock.plan(closed([0]*8))==(8-offered,'extra_observation')
        assert clock.step==16
        assert clock.plan(closed([0,1,1,1,1,1,0,0]))==(8,'native')
        later=Schedule(arm)
        assert later.plan(closed([1,1,1,0,0,0,0,0]))==(8,'native')
        assert later.plan(closed([0,1,1,1,0,0,0,0]))==(8,'native')
    for suite, path in (('plus',base.RENDERER_SOURCE),('clean',base.ROOT/'phase1/scripts/run_diagnostic.py')):
        compile(variable_source(path.read_text(),suite),str(path),'exec')


def raw_roster():
    return {r['case_id']:r for r in READ(NATIVE)['rows'] if r['arm']=='query_free_wrist_alignment'}


def coverage(roster):
    hard=set(READ(HARD)['synopsis']['Background Textures']['failed_all'])
    group={}
    rows=[]
    for case,row in roster.items():
        path=Path(row['metadata']).with_name('actions.npy')
        commands=np.load(path,allow_pickle=False)
        assert np.isin(commands[:,6],(-1,1)).all()
        clock=Schedule(ARMS[0])
        hit=None
        for start in range(0,len(commands)-WIDTH+1,WIDTH):
            assert start==clock.step
            take,reason=clock.plan(commands[start:start+WIDTH,6]>0)
            if reason=='grasp_split':
                hit=start+take
                break
        rows.append(dict(case=case,category=row['category'],common_failure=case in hard,
                         possible_nominal_first_grasp_refresh=hit,command_hash=sha(path)))
    for name in ('Clean','Light Conditions','Background Textures','Sensor Noise','common_failure'):
        chosen=[r for r in rows if (r['category']==name or (name=='common_failure' and r['common_failure']))]
        group[name]=dict(cases=len(chosen),possible=sum(r['possible_nominal_first_grasp_refresh'] is not None for r in chosen))
    return rows,group


def freeze():
    assert not PLAN.exists()
    fixture()
    manifest,protocol=base.reference.checked()
    checkpoint=base.archived.checked()['source_checkpoint']
    old=READ(base.ANCHOR)
    assert old['complete_protocol'] and old['protocol']==protocol['identity_sha256']
    assert old['checkpoints']['candidate']==checkpoint['receipt']['sha256'] and checkpoint['step']==10000
    roster=raw_roster()
    cases=manifest['case_ids']
    assert len(cases)==140 and list(roster)==cases
    assert all(roster[r['case_id']]['success']==r['candidate'] for r in old['rows'])
    potential,summary=coverage(roster)
    assert summary['common_failure']['possible']>0
    coverage_file=ROOT/'archive_opportunity.json'
    assert not coverage_file.exists()
    write(coverage_file,dict(summary=summary,rows=potential,only_existing_actions=True))
    files=(Path(__file__),ROOT/'GPU.sbatch',ROOT/'CPU.sbatch',coverage_file,base.ANCHOR,NATIVE,OLD,HARD,
           Path(base.__file__),base.reference.MANIFEST,base.archived.PLAN,base.renderer.CONTRACT,base.RENDERER_SOURCE,
           base.ROOT/'phase1/scripts/run_diagnostic.py',base.ROOT/'alignment/v33/evaluate.py',
           base.ROOT/'alignment/cosmos_eval_shard.py')
    p=dict(sources={str(path):sha(path) for path in files},arms=ARMS,checkpoint=checkpoint,
           cases=cases,protocol=protocol['identity_sha256'],renderer=base.renderer.checked(base.renderer.CONTRACT)['identity_sha256'],
           budget_bytes=240_000_000,horizon=520,
           rule='At the first planned close only, if three consecutive close commands begin at index 1–5, split just before or just after the first one.',
           seed='Each nominal eight-step grid uses the original seed; the one extra read reuses that grid seed and returns to the original grid.',
           clean_gate='Each arm must independently pass all fixed 20 clean cases before all 120 original Plus cases.',
           main='Paired original Plus whole-roster; Background Textures predesignated and original native outcome retained.',
           plus_fit_inputs=0,optimizer_updates=0,formal_holdout_accessed=False,shared_writes=0)
    p['identity_sha256']=digest(p)
    write(PLAN,p)
    print('GRASP_TRANSITION_REFRESH_LOCKED',p['identity_sha256'],summary,flush=True)


def checked():
    p=READ(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(path)==h for path,h in p['sources'].items())
    _,protocol=base.reference.checked()
    assert protocol['identity_sha256']==p['protocol'] and [r['case_id'] for r in protocol['cases']]==p['cases']
    return p,protocol


def render_server(pipe,suite,destination,mode,*,contract):
    from v154_wrist_metric_correspondence.compact_video import render_compact, write_video

    if suite=='plus':
        import evaluate_plus as target
        name='run'
    else:
        import run_diagnostic as target
        name='rollout'
    function=getattr(target,name)
    namespace=dict(vars(target),mp4=write_video)
    exec(compile(variable_source(inspect.getsource(function),suite),target.__file__,'exec'),namespace)
    with patch.object(target,name,namespace[name]):
        return render_compact(pipe,suite,destination,mode,contract)


def run_trial(policy,process,pipe,spec,dest,*,arm):
    state=Schedule(arm)
    reset=policy.reset()
    expected=spec['policy_seed']
    assert policy.calls==reset['counter']==reset['reference_cache_entries_after']==0 and reset['RNG_seed']==expected
    write(dest/'reset.json',reset)
    pipe.send(('trial',spec,str(dest)))
    last=time.monotonic()
    plans=[]
    with (dest/'action_trace.jsonl').open('x') as trace:
        while True:
            if pipe.poll(.25):
                reply=pipe.recv()
                kind=reply[0]
                if kind=='action':
                    _,obs,seed=reply
                    logical=expected+state.step//WIDTH
                    assert seed==expected and policy.calls==len(plans)
                    with patch.object(base,'seed_for',return_value=logical):
                        block=policy.action(obs,seed)
                    assert policy.actual_seed==logical and block.shape==(WIDTH,7) and np.isfinite(block).all()
                    origin=state.step
                    take,reason=state.plan(block[:,6]<.5)
                    plans.append(block.copy())
                    trace.write(json.dumps(dict(step=origin,take=take,reason=reason,video_seed=logical,
                          plan_sha256=hashlib.sha256(block.tobytes()).hexdigest()))+'\n')
                    pipe.send(('actions',block[:take].copy()))
                    last=time.monotonic()
                elif kind=='result':
                    result=reply[1]
                    assert len(plans)<=66 and result['steps']<=state.step
                    np.save(dest/'planned.npy',np.stack(plans),allow_pickle=False)
                    return dict(result,nominal_replan_steps=WIDTH,dynamic_grasp_refresh=True,arm=arm)
                elif kind=='error':
                    raise RuntimeError(reply[1])
            if not process.is_alive() or time.monotonic()-last>180:
                raise RuntimeError('renderer exited or exceeded the existing response timeout')


def validate(dest,result,case,model,protocol):
    assert result['status']=='completed' and not result['exceptions']
    assert result['arm']==model['arm'] and result['dynamic_grasp_refresh']
    assert isinstance(result['success'],bool) and 1<=result['steps']<=520
    if result['success']:
        assert result['termination_reason']=='simulator_success'
    else:
        assert result['termination_reason'] in ('520_step_limit','simulator_done')
        if result['termination_reason']=='520_step_limit':
            assert result['steps']==520
    lock=READ(dest/'trial_contract.json')
    assert lock['case_id']==case['case_id'] and lock['spec']==case['spec']
    assert lock['checkpoint_sha256']==model['sha256'] and lock['protocol_sha256']==protocol['identity_sha256']
    assert READ(dest/'canonical_start_guard.json')['passed'] and READ(dest/'raw_initial_state_guard.json')['passed']
    assert READ(dest/'first_current_before_guard.json')['actual']==READ(case['canonical_start_reference'])
    reset=READ(dest/'reset.json')
    seed=case['spec']['policy_seed']
    assert reset['counter']==reset['action_chunk_index']==reset['reference_cache_entries_after']==0 and reset['RNG_seed']==seed
    trace=[json.loads(line) for line in (dest/'action_trace.jsonl').read_text().splitlines()]
    plans=np.load(dest/'planned.npy',allow_pickle=False)
    assert plans.shape==(len(trace),WIDTH,7)
    physical=[]
    state=Schedule(model['arm'])
    for note,block in zip(trace,plans,strict=True):
        assert note['step']==state.step and note['step']<result['steps']
        assert note['video_seed']==seed+state.step//WIDTH and note['plan_sha256']==hashlib.sha256(block.tobytes()).hexdigest()
        take,reason=state.plan(block[:,6]<.5)
        assert (take,reason)==(note['take'],note['reason'])
        physical.append(block[:take])
    assert result['steps']<=state.step
    issued=np.concatenate(physical)[:result['steps']].copy()
    issued[:,6]=np.where(issued[:,6]<.5,1.,-1.)
    np.testing.assert_array_equal(issued,np.load(dest/'actions.npy',allow_pickle=False))
    return trace


def score(arm,shard):
    checked()
    directory=ROOT/arm
    directory.mkdir(exist_ok=True)
    if shard:
        assert READ(directory/'verified_clean.json')['successes']==20
    with patch.multiple(base,BASE=directory,ARM=arm,SPAN=WIDTH,checked=checked,render_server=render_server,
                        run_trial=partial(run_trial,arm=arm),validate=validate):
        base.score(shard)


def audit(arm,jobs):
    p,protocol=checked()
    roster=raw_roster()
    assert len(jobs) in (1,6)
    arrays,sources=[],{}
    start=0 if len(jobs)==1 else 1
    for shard,job in enumerate(jobs,start):
        slurm_done(job)
        src=ROOT/arm/f'GPU_{job}/status.json'
        packet=READ(src)
        assert packet['status']=='completed' and packet['model']['arm']==arm and packet['shard']==shard
        assert packet['eval_plan_sha256']==p['identity_sha256'] and len(packet['results'])==20
        sources[str(src)]=sha(src)
        for case,result in zip(protocol['cases'][20*shard:20*(shard+1)],packet['results'],strict=True):
            cid=case['case_id']
            folder=ROOT/arm/'rollout_storage/rollouts'/case['suite']/cid
            measured=READ(folder/'metadata.json')
            assert result=={k:measured[k] for k in result}
            trace=validate(folder,measured,case,packet['model'],protocol)
            native=roster[cid]
            position=[note['step']+note['take'] for note in trace if note['reason']=='grasp_split']
            assert len(position)<=1
            actuated=np.load(folder/'actions.npy',allow_pickle=False)
            original=np.load(Path(native['metadata']).with_name('actions.npy'),allow_pickle=False)
            limit=position[0] if position else len(actuated)
            np.testing.assert_array_equal(actuated[:limit],original[:limit])
            if not position:
                np.testing.assert_array_equal(actuated,original)
                assert measured['success']==native['success']
            arrays.append(dict(case=cid,category=case['category'],success=measured['success'],native=native['success'],
                               scheduled_refresh=position,actual_extra_observation=any(q['reason']=='extra_observation' for q in trace),
                               metadata=str(folder/'metadata.json'),steps=len(actuated),plans=len(trace)))
    target=ROOT/arm/('verified_clean.json' if start==0 else 'verified_plus.json')
    assert not target.exists()
    counts={}
    for name in ('all',*sorted({r['category'] for r in arrays})):
        rows=[r for r in arrays if name=='all' or r['category']==name]
        counts[name]=dict(n=len(rows),successes=sum(r['success'] for r in rows),native=sum(r['native'] for r in rows),
                          actual_extra=sum(r['actual_extra_observation'] for r in rows),
                          gains=[r['case'] for r in rows if r['success'] and not r['native']],
                          losses=[r['case'] for r in rows if r['native'] and not r['success']])
    write(target,dict(plan=p['identity_sha256'],sources=sources,metrics=counts,successes=counts['all']['successes'],rows=arrays))
    print('GRASP_REFRESH_VERIFIED',arm,counts,flush=True)
    return counts


def launch(arm,job):
    if audit(arm,[job])['all']['successes']!=20:
        print('GRASP_REFRESH_CLEAN_GATE_FAILED',arm,flush=True)
        return
    queued=[]
    for shard in range(1,7):
        node=NODES[(shard+ARMS.index(arm))%len(NODES)]
        request=['sbatch','--parsable',f'--nodelist={node}',str(ROOT/'GPU.sbatch'),arm,str(shard)]
        result=subprocess.check_output(request,text=True).strip()
        queued.append(result)
        with (ROOT/arm/'plus_submission.tsv').open('a') as f:
            f.write(f'{shard}\t{result}\n')
    job=subprocess.check_output(['sbatch','--parsable','--dependency=afterok:'+':'.join(queued),
                                 str(ROOT/'CPU.sbatch'),'audit',arm,*queued],text=True).strip()
    write(ROOT/arm/'plus_jobs.json',dict(gpu=queued,audit=job))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    stages=cli.add_subparsers(dest='stage',required=True)
    stages.add_parser('freeze')
    s=stages.add_parser('score')
    s.add_argument('arm',choices=ARMS)
    s.add_argument('shard',type=int,choices=range(7))
    a=stages.add_parser('audit')
    a.add_argument('arm',choices=ARMS)
    a.add_argument('jobs',nargs=6)
    q=stages.add_parser('launch')
    q.add_argument('arm',choices=ARMS)
    q.add_argument('job')
    options=vars(cli.parse_args())
    {'freeze':freeze,'score':score,'launch':launch,'audit':audit}[options.pop('stage')](**options)
