"""Recompute per-episode and per-task correctness from the fixed object pairs."""

from collections import defaultdict
from statistics import mean
import sys

from v33.common import now,sha,write
from v166_clean_object_motion_readout.audit import interval
from v166_clean_object_motion_readout.probe import slurm_done
from .probe import BASE, MODEL_NAMES, PLAN, read


def verify(job):
    slurm_done(job)
    plan=read(PLAN); path=BASE/f'GPU_{job}'/'completed.json'; receipt=read(path)
    assert receipt['job']==job and receipt['plan']==plan['identity_sha256']
    assert receipt['weights_unchanged'] and receipt['original_clean_only'] and receipt['rollouts']==receipt['policy_updates']==0
    assert all(sha(p)==h for p,h in plan['sources'].items())
    rows=plan['rows']['validation']; probabilities=receipt['probabilities']; summaries={}
    tasks={row['window']['task_index'] for row in rows}
    for task in (None,*sorted(tasks)):
        correctly=defaultdict(lambda: defaultdict(list)); brier=defaultdict(list)
        for name in MODEL_NAMES:
            assert len(probabilities[name])==len(rows)
            for row,p in zip(rows,probabilities[name],strict=True):
                window=row['window']; target=row['second_moves']
                assert 0<=p<=1
                if task is None or window['task_index']==task:
                    score=.5 if p==.5 else float((p>.5)==target)
                    correctly[name][window['episode_index']].append(score)
                    brier[name].append((p-target)**2)
        grouped={name:{ep:mean(values) for ep,values in eps.items()} for name,eps in correctly.items()}
        local=grouped['local']; assert all(local.keys()==values.keys() for values in grouped.values())
        summaries['all' if task is None else str(task)]=dict(episodes=len(local),pairs=len(brier['local']),
            episode_macro_correct={name:mean(values.values()) for name,values in grouped.items()},
            pair_mean_brier={name:mean(values) for name,values in brier.items()},
            local_minus_geometry_interval=interval([v-grouped['geometry'][e] for e,v in local.items()]),
            local_minus_swapped_interval=interval([v-grouped['local_locations_swapped'][e] for e,v in local.items()]))
    output=BASE/'verified.json'; assert not output.exists()
    write(output,dict(job=job,utc=now(),plan_sha256=sha(PLAN),source_sha256=sha(path),
                      metrics=summaries,policy_updates=0,new_rollouts=0))
    print(summaries['all'],flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
