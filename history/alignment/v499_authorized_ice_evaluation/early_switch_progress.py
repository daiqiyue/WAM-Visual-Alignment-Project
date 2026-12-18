"""Verify completed early-switch trials without counting unexecuted cases."""

import json
from hashlib import sha256
from math import ulp
from pathlib import Path

import numpy as np

from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial
from v497_early_envelope_policy_switch.gate import Gate

from .recover import PROTOCOL, identity, read


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent/'v497_early_envelope_policy_switch'
BRANCH = ROOT/'development/early_envelope_policy_switch'
NATIVE = HERE.parent/'v184_query_free_wrist_policy/development/summary.json'


def check(record, case, packet, prior, plan):
    cid = record['case_id']
    assert cid==case['case_id'] and case['suite']=='plus'
    folder = BRANCH/'private_rollouts/rollouts/plus'/cid
    verified = check_trial(folder,case,packet['model'],plan['protocol'],require_v94_observer=False)
    assert bool(verified['success']) is record['success'] and verified['steps']==record['steps']
    first = read(case['canonical_start_reference'])
    assert read(folder/'first_current_before_guard.json')['actual']==first
    original = Path(prior['metadata']).with_name('actions.npy')
    assert sha(original)==prior['executed_action_array_sha256']
    before = np.load(original,allow_pickle=False)
    after = np.load(folder/'actions.npy',allow_pickle=False)
    log = folder/'trajectory_route.jsonl'
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(rows)==(len(after)+7)//8
    rule = Gate(plan['recipe']['rules'])
    observed = []
    for i,row in enumerate(rows):
        step = i*8
        assert (row['step'],row['chunk'],row['actual_video_seed'])==(step,i,case['spec']['policy_seed']+i)
        expected = rule.observe(first['instruction'],row['proprio'])
        if expected['distance']!=row['distance']:
            assert expected['distance'] is not None and row['distance'] is not None
            assert abs(expected['distance']-row['distance'])<=4*ulp(max(expected['distance'],row['distance']))
            expected['distance'] = row['distance']
        assert all(row[key]==val for key,val in expected.items())
        if expected['trigger']:
            observed.append(step)
        rule.record(after[step:step+8,6]>0)
    assert len(observed)<=1
    switch = observed[0] if observed else None
    if switch is None:
        np.testing.assert_array_equal(after,before)
        assert record['success']==bool(prior['success'])
    else:
        np.testing.assert_array_equal(after[:switch],before[:switch])
    overlap = min(len(before),len(after))
    changed = np.flatnonzero((after[:overlap]!=before[:overlap]).any(axis=1))
    return dict(case=cid,category=case['category'],job=packet['job'],success=record['success'],
                native_success=bool(prior['success']),steps=len(after),native_steps=len(before),switch_step=switch,
                first_actual_change=int(changed[0]) if len(changed) else None,trace_sha256=sha(log),
                actual_action_sha256=verified['executed_action_array_sha256'],video=verified['video'])


def main():
    protocol, plan = read(PROTOCOL), read(BRANCH/'plan.json')
    assert plan['identity_sha256']==identity(plan) and plan['protocol']==protocol['identity_sha256']==identity(protocol)
    assert [r['case_id'] for r in protocol['cases']]==plan['cases']
    native = {r['case_id']:r for r in read(NATIVE)['rows'] if r['arm']=='query_free_wrist_alignment'}
    jobs = read(ROOT/'plus_jobs.json')['gpu']
    assert len(jobs)==6
    rows, sources = [], {}
    for shard,job in enumerate(jobs,1):
        path = BRANCH/f'shard{shard}/GPU_{job}/status.json'
        if not path.is_file():
            continue
        content = path.read_bytes()
        packet = json.loads(content)
        assert packet['job']==job and packet['eval_plan_sha256']==plan['identity_sha256']
        assert 0<=len(packet['results'])<=20
        if packet['status']=='completed':
            assert len(packet['results'])==20
        selected = protocol['cases'][20*shard:20*shard+len(packet['results'])]
        for record,case in zip(packet['results'],selected,strict=True):
            rows.append(check(record,case,packet,native[case['case_id']],plan))
        sources[str(path)] = sha256(content).hexdigest()
    utc = now()
    out = HERE/f"early_switch_progress_{utc[:19].replace('-','').replace(':','')}Z.json"
    assert not out.exists()
    write(out,dict(utc=utc,plan=plan['identity_sha256'],direct_cases=len(rows),full_development_scope=120,rows=rows,
                   partial=True,sources=sources))
    switched = [(r['case'],r['switch_step'],r['first_actual_change'],r['success'],r['native_success']) for r in rows if r['switch_step'] is not None]
    print(out,len(rows),sum(r['success'] for r in rows),sum(r['native_success'] for r in rows),switched,flush=True)


if __name__=='__main__':
    main()
