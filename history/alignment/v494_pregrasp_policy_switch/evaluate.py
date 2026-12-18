"""Run the same frozen pair with an early clean-calibrated switch."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np

from v33.common import digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v425_clean_trajectory_switch import evaluate as old
from v487_grasp_transition_refresh import evaluate as reference
from v493_pregrasp_coverage import readback as evidence

from . import gate


ROOT = Path(__file__).resolve().parent
ARM = 'pregrasp_policy_switch'
OUT = ROOT/'development'
BRANCH = OUT/ARM
PLAN = BRANCH/'plan.json'
READOUT = evidence.ROOT/'verified.json'
read = old.read
PREVIOUS = old.PLAN
ARCHIVE = evidence.ARCHIVE
NODES = ('compute-node','compute-node','compute-node')
ICE_NODES = ('compute-node','compute-node','compute-node')


def verify_archived_gate(summary):
    """Independently recover the first trigger without using later commands."""
    native = reference.raw_roster()
    _, protocol = reference.checked()
    setup = {row['case_id']: row for row in protocol['cases']}
    measured = {}
    for row in read(ARCHIVE)['rows']:
        cid = row['case']
        folder = Path(row['metadata']).parent
        trace = folder/'trajectory_route.jsonl'
        assert sha(trace) == row['trace_sha256']
        original = Path(native[cid]['metadata']).with_name('actions.npy')
        assert sha(original) == native[cid]['executed_action_array_sha256']
        actions = np.load(original,allow_pickle=False)
        gate_instance = gate.Gate(summary['calibration'])
        instruction = read(setup[cid]['canonical_start_reference'])['instruction']
        first = None
        for note in trace.read_text().splitlines():
            record = json.loads(note)
            t = record['step']
            if row['switch_step'] is not None and t>row['switch_step']:
                break
            assert t == gate_instance.calls*8
            outcome = gate_instance.observe(instruction,record['proprio'])
            if outcome['trigger']:
                first = t
                break
            stop = min(t+8, len(actions))
            gate_instance.record(actions[t:stop,6]>0)
        assert first == summary['rows'][cid]['triggers']['joint'], (cid,first)
        measured[cid] = first
    assert len(measured) == 140
    assert sum(step is not None for step in measured.values()) == 24
    return measured


def freeze():
    gate.fixture()
    summary = read(READOUT)
    assert summary['sources'][str(Path(evidence.__file__))] == sha(evidence.__file__)
    assert summary['reports']['Clean']['joint']['cases'] == 0
    assert summary['reports']['Plus']['joint']['cases'] == 24
    assert summary['reports']['Common background failures']['joint']['cases'] == 14
    assert summary['new_rollouts'] == summary['new_policy_updates'] == 0
    archived = verify_archived_gate(summary)
    parent = read(PREVIOUS)
    trained = old.mix.checked()
    assert parent['original_clean_only'] and parent['development_only']
    assert parent['point'] == trained['native']
    _, protocol = reference.checked()
    assert parent['cases'] == [row['case_id'] for row in protocol['cases']]
    assert parent['protocol'] == protocol['identity_sha256'] and parent['replan_steps'] == 8
    assert old.endpoint.quota()['hard_limit_bytes'] - old.endpoint.quota()['used_bytes'] >= old.endpoint.shared.hard.LOCAL_BYTES+30_000_000
    inputs = (Path(__file__),Path(gate.__file__),Path(old.__file__),PREVIOUS,READOUT,reference.PLAN,ARCHIVE,old.mix.PLAN,
              Path(old.texture.__file__),Path(old.endpoint.RUNNER.__file__),old.endpoint.RENDERER.CONTRACT,
              ROOT/'GPU.sbatch',ROOT/'CPU.sbatch')
    plan = {key:parent[key] for key in ('point','cases','protocol','replan_steps','clean_fixture','renderer')}
    recipe = dict(anchor=trained['native']['receipt']['sha256'], donor=trained['donor']['receipt']['sha256'],
                  rules=summary['calibration'], stride=8, switch_rule='elapsed + measured path above original clean thresholds before sustained closure')
    plan.update(arm=ARM, recipe=recipe, recipe_sha256=digest(recipe), archived_first_triggers=archived,
                score_all_cases=True, development_only=True, original_clean_only=True, optimizer_updates=0, shared_writes=0,
                sources={str(path):sha(path) for path in inputs})
    plan['identity_sha256']=digest(plan)
    BRANCH.mkdir(parents=True,exist_ok=True)
    assert not PLAN.exists()
    write(PLAN,plan)
    print('PREGRASP_SWITCH_LOCKED',plan['identity_sha256'],flush=True)


def checked():
    plan=read(PLAN)
    assert plan['identity_sha256']==digest({key:value for key,value in plan.items() if key!='identity_sha256'})
    assert all(sha(path)==value for path,value in plan['sources'].items())
    _, protocol=reference.checked()
    assert protocol['identity_sha256']==plan['protocol'] and [r['case_id'] for r in protocol['cases']]==plan['cases']
    return plan,protocol


class Policy(old.Policy):
    def __init__(self,runtime,name):
        with patch.multiple(old.gate,Gate=gate.Gate,load_rules=lambda:read(PLAN)['recipe']['rules']):
            super().__init__(runtime,name)

    def action(self,current,seed):
        act=super().action(current,seed)
        if not getattr(self,'ipc_preflight_active',False):
            assert act.shape==(8,7)
            self.route.record(act[:,6]<.5)
        return act


def score(shard):
    checked()
    if shard:
        assert read(ROOT/'verified_clean.json')['successes']==20
    with patch.multiple(old,BASE=ROOT,OUT=OUT,BRANCH=BRANCH,PLAN=PLAN,ARM=ARM,Policy=Policy):
        old.score(shard)


def check_one(folder,case,record,native,plan):
    rules=plan['recipe']['rules']
    archive=Path(native['metadata']).parent
    first=read(case['canonical_start_reference'])
    assert read(folder/'canonical_start_guard.json')['actual']==first
    trace=[json.loads(line) for line in (folder/'trajectory_route.jsonl').read_text().splitlines()]
    actions=np.load(folder/'actions.npy',allow_pickle=False)
    origin=np.load(archive/'actions.npy',allow_pickle=False)
    assert sha(folder/'actions.npy')==record['executed_action_array_sha256']
    assert sha(archive/'actions.npy')==native['executed_action_array_sha256']
    assert len(trace)==(len(actions)+7)//8
    gate_instance=gate.Gate(rules)
    with np.load(folder/'first_current_before_guard.npz',allow_pickle=False) as start:
        np.testing.assert_array_equal(start['proprio'],trace[0]['proprio'])
    switch=None
    for index,row in enumerate(trace):
        assert row['step']==index*8 and row['chunk']==index
        assert row['actual_video_seed']==case['spec']['policy_seed']+index
        expected=gate_instance.observe(first['instruction'],row['proprio'])
        assert all(row[key]==value for key,value in expected.items())
        if expected['trigger']:
            assert switch is None
            switch=row['step']
        gate_instance.record(actions[8*index:8*(index+1),6]>0)
    limit=switch if switch is not None else len(actions)
    np.testing.assert_array_equal(actions[:limit],origin[:limit])
    if switch is None:
        np.testing.assert_array_equal(actions,origin)
        assert bool(record['success'])==bool(native['success'])
    return switch


def audit(jobs):
    plan,protocol=checked()
    assert len(jobs) in (1,6)
    initial=0 if len(jobs)==1 else 1
    sources,rows={},[]
    native=reference.raw_roster()
    for shard,job in enumerate(jobs,initial):
        slurm_done(job)
        path=BRANCH/f'verified_shard{shard}.json'
        if not path.exists():
            with patch.multiple(old,BASE=ROOT,OUT=OUT,BRANCH=BRANCH,PLAN=PLAN,ARM=ARM,Policy=Policy):
                old.audit(shard,job)
        packet=read(path)
        assert packet['eval_plan_sha256']==plan['identity_sha256']
        assert [r['case_id'] for r in packet['rows']]==plan['cases'][20*shard:20*(shard+1)]
        sources[str(path)]=sha(path)
        for case,row in zip(protocol['cases'][20*shard:20*(shard+1)],packet['rows'],strict=True):
            cid=case['case_id']
            switch=check_one(Path(row['metadata']).parent,case,row,native[cid],plan)
            rows.append(dict(case=cid,category=row['category'],success=bool(row['success']),native=bool(native[cid]['success']),
                             switch_step=switch,metadata=row['metadata']))
    groups={}
    for name in ('all',*sorted({row['category'] for row in rows})):
        selected=[r for r in rows if name=='all' or r['category']==name]
        groups[name]=dict(n=len(selected),success=sum(r['success'] for r in selected),native=sum(r['native'] for r in selected),
                         switched=sum(r['switch_step'] is not None for r in selected),
                         gained=[r['case'] for r in selected if r['success'] and not r['native']],
                         lost=[r['case'] for r in selected if not r['success'] and r['native']])
    report=dict(plan=plan['identity_sha256'],sources=sources,rows=rows,groups=groups,successes=groups['all']['success'])
    output=ROOT/('verified_clean.json' if not initial else 'verified_plus.json')
    assert not output.exists()
    write(output,report)
    print('PREGRASP_SWITCH_VERIFIED',groups,flush=True)
    return report


def submit(args,backup):
    result=subprocess.run(['sbatch','--parsable',*args],text=True,capture_output=True)
    if result.returncode and 'QOSMaxSubmitJobPerUserLimit' in result.stderr:
        result=subprocess.run(['sbatch','--parsable',*backup],text=True,capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    job=result.stdout.strip()
    assert job.isdecimal(),job
    return job


def launch(job):
    with (ROOT/'plus_submission.tsv').open('a+') as journal:
        fcntl.flock(journal,fcntl.LOCK_EX)
        clean=ROOT/'verified_clean.json'
        report=read(clean) if clean.exists() else audit([job])
        final=ROOT/'plus_jobs.json'
        if report['successes']!=20 or final.exists():
            return
        plan,_=checked()
        assert report['plan']==plan['identity_sha256'] and all(sha(p)==h for p,h in report['sources'].items())
        journal.seek(0)
        prior=dict(line.split() for line in journal if line.strip())
        for shard in range(1,7):
            key=str(shard)
            if key not in prior:
                gpu=[str(ROOT/'GPU.sbatch'),key]
                main=[f'--nodelist={NODES[(shard-1)%3]}',*gpu]
                extra=['--partition=ice-gpu','--qos=coc-ice',f'--nodelist={ICE_NODES[(shard-1)%3]}',*gpu]
                prior[key]=submit(main,extra)
                journal.write(f'{shard}\t{prior[key]}\n')
                journal.flush()
        gpu=[prior[str(i)] for i in range(1,7)]
        cpu=['--dependency=afterok:'+':'.join(gpu),str(ROOT/'CPU.sbatch'),'audit',*gpu]
        write(final,dict(gpu=gpu,audit=submit(cpu,['--qos=coc-ice',*cpu])))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze','score','audit','launch'))
    cli.add_argument('args',nargs='*')
    o=cli.parse_args()
    {'freeze':freeze,'score':lambda:score(int(o.args[0])),'audit':lambda:audit(o.args),
     'launch':lambda:launch(o.args[0])}[o.mode]()
