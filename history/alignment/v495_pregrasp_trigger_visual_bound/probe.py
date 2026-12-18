"""Measure whether same-state visual recovery can still help at the frozen gate."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v415_visual_recovery_bound import probe as prior


ROOT = Path(__file__).resolve().parent
PLAN = ROOT/'plan.json'
GATE = ROOT.parent/'v493_pregrasp_coverage/verified.json'
POLICY = ROOT.parent/'v494_pregrasp_policy_switch/development/pregrasp_policy_switch/plan.json'
FIXED = prior.BASE/'verified.json'
DURATION = ROOT.parent/'v428_visual_recovery_duration/verified.json'
MODE = 'both_at_gate'
SHARDS = 3
read = prior.read
restore = prior.one


def freeze():
    gate, route, fixed, duration = map(read,(GATE,POLICY,FIXED,DURATION))
    parent = prior.checked()
    assert fixed['plan']==parent['identity_sha256'] and fixed['privileged_diagnostic'] and duration['privileged']
    assert not gate['formal_holdout_opened'] and len(gate['rows'])==140
    assert route['sources'][str(GATE)]==sha(GATE)
    sources = {str(path):sha(path) for path in (Path(__file__),Path(prior.__file__),prior.PLAN,GATE,POLICY,FIXED,DURATION,
                                                  ROOT/'GPU.sbatch',ROOT/'CPU.sbatch')}
    for source in (fixed['sources'],duration['sources']):
        for path, value in source.items():
            assert sha(path)==value
            sources[path]=value
    locked = {}
    branch = {}
    for cid,row in gate['rows'].items():
        step = row['triggers']['joint']
        if not row['common'] or step is None:
            continue
        assert not row['original_success'] and cid in parent['cases']
        assert route['archived_first_triggers'][cid]==step and step%8==0 and 64<step<520
        source = parent['cases'][cid]
        assert not source['success'] and source['steps']==520
        required = {source[key] for key in ('actions','metadata','initial','plus_bddl','clean_bddl','plus_init')}
        required.add(source['case']['canonical_start_reference'])
        for path in required:
            assert sha(path)==parent['sources'][path]
            sources[path]=parent['sources'][path]
        locked[cid]=dict(source,gate_step=step)
        branch[cid]={'gate':step,'native_first_contact':row['first_contact'],
                     **{r['condition']:r['success'] for r in fixed['rows'] if r['case']==cid},
                     **{r['condition']:r['success'] for r in duration['rows'] if r['case']==cid}}
        assert set(branch[cid])=={'gate','native_first_contact','wrist_64','both_64','both_192','until_128','until_256'}
    assert len(locked)==14
    order=sorted(locked)
    plan=dict(source_checkpoint=parent['source_checkpoint'],protocol=parent['protocol'],cases=locked,
              shards={str(i):order[i::SHARDS] for i in range(SHARDS)}, archived_control=branch,
              privileged_diagnostic=True, new_updates=0,new_scored_evaluation_trials=0,formal_cases=0,plus_training_inputs=0,
              conditions=[MODE],sources=sources)
    plan['identity_sha256']=digest(plan)
    assert not PLAN.exists()
    write(PLAN,plan)
    print('ADAPTIVE_VISUAL_DIAGNOSTIC_LOCKED',plan['identity_sha256'],len(order),
          Counter((r['gate']<=192,r['both_64'],r['both_192']) for r in branch.values()),flush=True)


def checked():
    plan=read(PLAN)
    assert plan['identity_sha256']==digest({key:value for key,value in plan.items() if key!='identity_sha256'})
    assert all(sha(path)==value for path,value in plan['sources'].items())
    return plan


def adaptive(runtime,env_class,record,archived,initial,condition):
    name,_,both=condition
    assert name==MODE and both
    return restore(runtime,env_class,record,archived,initial,(name,record['gate_step'],True))


def run(shard):
    with patch.multiple(prior,BASE=ROOT,PLAN=PLAN,SHARDS=SHARDS,PILOT_CASES=0,checked=checked,
                        CONDITIONS=((MODE,0,True),),one=adaptive):
        prior.run(shard)


def audit(jobs):
    plan=checked()
    assert len(jobs)==SHARDS and len(set(jobs))==SHARDS
    inputs,rows={},{}
    for shard,job in enumerate(jobs):
        slurm_done(job)
        source=ROOT/f'GPU_{job}'/'completed.json'
        report=read(source)
        assert report['plan']==plan['identity_sha256'] and report['shard']==shard and not report['pilot']
        assert report['release_checkpoint']==plan['source_checkpoint']['receipt']['sha256']
        assert report['no_new_model_updates']
        assert [row['case'] for row in report['rows']]==plan['shards'][str(shard)]
        inputs[str(source)]=sha(source)
        for row in report['rows']:
            cid=row['case']
            case=plan['cases'][cid]
            branch=case['gate_step']
            original=np.load(case['actions'],allow_pickle=False)
            real=np.load(row['actions'],allow_pickle=False)
            assert row['condition']==MODE and row['branch_step']==branch and row['checked_steps']==row['final_step']
            assert row['archived_first_block_sha256']==prior.array_hash(original[branch:branch+8])
            assert row['past_actions_sha256']==prior.array_hash(original[:branch])
            assert row['first_seed']==7+branch//8 and row['seeds']==[7+i//8 for i in range(branch,row['final_step'],8)]
            assert sha(row['actions'])==row['actions_sha256'] and real.shape==(row['final_step']-branch,7)
            assert (row['success'] or row['simulator_done'] or row['final_step']==520) and np.isfinite(real).all()
            rows[cid]=dict(row,earlier=plan['archived_control'][cid])
    assert set(rows)==set(plan['cases'])
    groups={}
    for label,subset in [('all',list(rows.values())),('gate_at_or_before_192',[r for r in rows.values() if r['branch_step']<=192]),
                         ('gate_after_192',[r for r in rows.values() if r['branch_step']>192])]:
        groups[label] = dict(cases=len(subset),adaptive=sum(row['success'] for row in subset),
                             fixed_64=sum(row['earlier']['both_64'] for row in subset),
                             fixed_192=sum(row['earlier']['both_192'] for row in subset))
    write(ROOT/'verified.json',dict(plan=plan['identity_sha256'],inputs=inputs,rows=rows,groups=groups,
          privileged_diagnostic=True,new_optimizer_updates=0,new_scored_evaluation_trials=0,formal_cases=0))
    print('ADAPTIVE_VISUAL_DIAGNOSTIC_VERIFIED',groups,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','run','audit'))
    cli.add_argument('args',nargs='*')
    a=cli.parse_args()
    {'freeze':freeze,'run':lambda:run(int(a.args[0])),'audit':lambda:audit(a.args)}[a.stage]()
