"""Independent exact-match readback across the original split."""
from collections import defaultdict
from statistics import mean
import math
import sys

from v33.common import now,sha,write
from v166_clean_object_motion_readout.probe import slurm_done

from .data import BASE,PLAN,read
from .probe import MODELS


def verify(job):
    slurm_done(job);p=read(PLAN);source=BASE/f'GPU_{job}'/'completed.json';r=read(source)
    assert r['job']==job and r['plan']==p['identity_sha256'] and all(sha(f)==h for f,h in p['sources'].items())
    assert r['weights_unchanged'] and r['original_clean_only'] and not r['policy_updates'] and not r['new_rollouts']
    assert r['video_lora_grad']>0 and r['direct_future_zero']; sample=p['rows']['validation']; stats={}
    for group in ('all','same_kind',*sorted(p['coverage']['validation']['task_windows'])):
        result={}
        for model in MODELS:
            track=defaultdict(list);assert len(r['scores'][model])==len(sample)
            for row,value in zip(sample,r['scores'][model],strict=True):
                assert math.isfinite(value) and -1.000001<=value<=1.000001
                w=row['window'];assert w['split']=='validation'
                if group=='all' or group==str(w['task_index']) or (group=='same_kind' and row['same_kind']):
                    expected=-1 if row['swap_wrist'] else 1
                    track[w['episode_index']].append(.5 if value==0 else int(value*expected>0))
            result[model]=dict(windows=sum(len(v) for v in track.values()),episodes=len(track),correct=sum(sum(v) for v in track.values()),
                               accuracy_episode_macro=mean(mean(v) for v in track.values()) if track else None)
        stats[group]=result
    out=BASE/'verified.json';assert not out.exists()
    write(out,dict(utc=now(),job=job,source_sha256=sha(source),coverage=p['coverage'],results=stats,video_lora_grad=r['video_lora_grad'],
         direct_future_zero=True,policy_updates=0,new_rollouts=0))
    print(stats['all'],flush=True)


if __name__=='__main__':verify(sys.argv[1])
