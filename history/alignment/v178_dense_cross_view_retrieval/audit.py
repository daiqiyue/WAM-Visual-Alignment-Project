"""Independently compare all fixed wrist-search predictions with original labels."""
from collections import defaultdict
from math import dist
from statistics import mean,median
import sys

from v33.common import now,sha,write
from v166_clean_object_motion_readout.probe import slurm_done

from .probe import BASE,MODES,PLAN,read


def verify(job):
    slurm_done(job);plan=read(PLAN);source=BASE/f'GPU_{job}'/'completed.json';receipt=read(source)
    assert receipt['job']==job and receipt['plan']==plan['identity_sha256'] and all(sha(f)==h for f,h in plan['source_hashes'].items())
    assert receipt['candidates_per_query']==196 and receipt['val_target_inputs']==receipt['policy_updates']==receipt['new_rollouts']==0
    assert receipt['original_clean_only'] and receipt['existing_action_memory_equal']
    rows=read(plan['source'])['rows']['validation']; output={}
    for bucket in ('all','same_kind'):
        results={}
        for name in MODES:
            scored=defaultdict(list)
            for row,pred in zip(rows,receipt['predictions'][name],strict=True):
                assert row['window']['split']=='validation' and len(pred)==2 and all(0<=v<=1 for r in pred for v in r)
                if bucket=='all' or row['same_kind']:
                    ep=row['window']['episode_index']
                    for xy,tgt in zip(pred,row['centers'],strict=True):
                        scored[ep].append(dist(xy,[(v+.5)/256 for v in tgt[1]])*256.)
            all_errors=[v for ev in scored.values() for v in ev]
            results[name]=dict(episode_count=len(scored),queries=len(all_errors),median_px=median(all_errors),
               episode_macro_mean_px=mean(mean(v) for v in scored.values()),within_one_token=sum(v<=256/14 for v in all_errors))
        output[bucket]=results
    dest=BASE/'verified.json';assert not dest.exists()
    write(dest,dict(utc=now(),job=job,sources_sha256=sha(source),validation=output,policy_updates=0,new_rollouts=0,real_clean_only=True))
    print(output,flush=True)


if __name__=='__main__':verify(sys.argv[1])
