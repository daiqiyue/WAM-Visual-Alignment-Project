"""Exercise actual RGB and official resets without instantiating an actor."""
from argparse import ArgumentParser
import os
import time
import traceback

import torch

from v33.common import allocation, now, write
from .environment import bind_renderer, initialized, signature
from .protocol import BASE, checked, read


def main():
    parser = ArgumentParser()
    parser.add_argument('stage', choices=('probe', 'full'))
    parser.add_argument('--probe-job')
    args = parser.parse_args()
    alloc = allocation()
    plan = checked()
    torch.set_num_threads(4)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    job = os.environ['SLURM_JOB_ID']
    array = os.environ.get('SLURM_ARRAY_JOB_ID')
    if args.stage == 'probe':
        assert args.probe_job is None and array is None
        shard = None
        selected = plan['probe']
    else:
        assert args.probe_job.isdecimal()
        earlier = read(BASE / 'readiness' / args.probe_job / 'result.json')
        assert earlier['status'] == 'completed' and earlier['stage'] == 'probe'
        assert earlier['protocol_sha256'] == plan['identity_sha256']
        assert [r['case_id'] for r in earlier['cases']] == plan['probe']
        shard = int(os.environ['SLURM_ARRAY_TASK_ID'])
        selected = plan['shards'][shard]
    index = {r['case_id']: r for r in plan['cases']}
    out = BASE / 'readiness' / job
    out.mkdir(parents=True, exist_ok=False)
    path = out / 'result.json'
    record = dict(status='running', UTC=now(), stage=args.stage, GPU_job=job, array=array, shard=shard,
                  protocol_sha256=plan['identity_sha256'], node=alloc['NodeList'], policy_actions=0,
                  loaded_policy=False, warmup_steps=plan['warmup_steps'], cases=[])
    write(path, record)
    binding, factory = bind_renderer(out)
    record['binding'] = binding
    for key in selected:
        started = time.monotonic()
        case = index[key]
        row = dict(case_id=key, category=case['category'], raw_float64_sha256=case['raw_float64_sha256'])
        try:
            with initialized(factory, case, plan['warmup_steps']) as (env, obs):
                first = signature(env, obs, case)
            with initialized(factory, case, plan['warmup_steps']) as (env, obs):
                second = signature(env, obs, case)
            row.update(first=first, repeated=second, repeated_exact=first == second,
                       cpu_warm_physics_exact=first['post_warmup_simulator_state_sha256'] == case['CPU_warm_physics_sha256'])
            assert row['repeated_exact'], [k for k in first if first[k] != second[k]]
            row['status'] = 'passed'
        except Exception:
            row.update(status='failed_infrastructure', error=traceback.format_exc())
        row['elapsed_seconds'] = time.monotonic() - started
        record['cases'].append(row)
        write(path, record)
        print(key, case['category'], row['status'], round(row['elapsed_seconds'], 2), flush=True)
    passed = sum(row['status'] == 'passed' for row in record['cases'])
    record.update(status='completed' if passed == len(selected) else 'infrastructure_failures',
                  passed=passed, planned=len(selected), finished_utc=now())
    write(path, record)
    if passed != len(selected):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
