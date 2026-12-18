"""Watch only the two pre-existing evaluation controllers and their own pending shards."""
from pathlib import Path
import subprocess
import time

from free_slot import HERE, digest, load, run


def main():
    lock = load(HERE/'placement_scope.json')
    assert all(digest(p)==h for p,h in lock['sources'].items())
    study = HERE.parents[1]/'teacher_mean_alignment'
    active = dict(lock['controllers'])
    deadline = time.monotonic()+lock['monitor_seconds']
    while active and time.monotonic()<deadline:
        for arm,cpu in list(active.items()):
            dev=study/'evaluations'/arm/'development'
            if (dev/'summary.json').exists():
                assert load(dev/'summary.json')['new_rollouts']==140
                del active[arm]
                continue
            if not (dev/'dispatch.json').exists():
                continue
            d=load(dev/'dispatch.json')
            assert d['cpu_job']==cpu and load(dev/'plan.json')['training_plan']==lock['training_plans'][arm]
            if d['status']!='submitted_candidate_shard' or not d['jobs']:
                continue
            shard=max(map(int,d['jobs']))
            job=d['jobs'][str(shard)]
            assert 0<=shard<7 and job.isdecimal()
            journal=HERE/f'{job}_placement.jsonl'
            if journal.exists() and any('"result": 0' in s for s in journal.read_text().splitlines()):
                continue
            try:
                run(arm,shard,job)
            except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as error:
                print('Scheduler read/update error:',arm,shard,job,str(error),flush=True)
        if active:
            time.sleep(60)
    print('Finished resource observation; active controllers at deadline:',active,flush=True)


if __name__=='__main__':
    main()
