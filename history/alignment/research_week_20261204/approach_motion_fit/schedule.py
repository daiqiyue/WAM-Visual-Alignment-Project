"""Freeze per-episode cross-fitted training triggers and untouched clean validation windows."""
import json
import sys
from pathlib import Path
import numpy as np
from research_week_20261204.causal_approach.gate import read,sha,train,score,timeline

HERE=Path(__file__).resolve().parent
W=HERE.parent
STAGE=W/'causal_approach'
def main():
    source=STAGE/'CPU_7551412'; old=STAGE/'stage_7551412'
    valgate=read(old/'parameters.json')
    previous={(r['episode'],r['frame']) for r in read(old/'windows.json') if r['method']=='observed'}
    subset=[];absent=[];folds={};original_labels={}
    for t in range(10):
        f=source/f'task_{t}.json';assert sha(f)==read(source/f'receipt_{t}.json')['sha256']
        records=read(f);ids=sorted(r['episode'] for r in records if r['split']=='train')
        fold={ep:n%5 for n,ep in enumerate(ids)};folds.update(fold)
        par={k:train([r for r in records if r['split']=='train' and fold[r['episode']]!=k]) for k in range(5)}
        for r in records:
            ep=r['episode'];k=fold.get(ep,-1);assert (k<0)==(r['split']=='validation')
            if ep in original_labels:raise ValueError('duplicate episode')
            original_labels[ep]=(t,r['contact'])
            p=valgate[str(t)] if k<0 else par[k]
            x,steps=timeline(r);where=steps[score(x,p)>=.5]
            if not len(where):
                absent.append(dict(episode=ep,reason='never_triggered',split=r['split']));continue
            start=int(where[0])
            for b in range(3):
                f=start+8*b
                if f+8>=r['steps']:
                    absent.append(dict(episode=ep,reason='future_outside_demonstration',frame=f,split=r['split']));continue
                subset.append(dict(task=t,episode=ep,raw_demo=r['raw_demo'],frame=f,trigger=start,block=b,
                    before_contact=r['contact']-f,pose=r['observations'][f//8],next_hand=r['observations'][f//8+1][:3],split=r['split'],fold=k))
    valid={(r['episode'],r['frame']) for r in subset if r['split']=='validation'}; assert valid==previous
    assert len(folds)==308 and len(original_labels)==378
    path=HERE/'clean_schedule.json';path.write_text(json.dumps(dict(windows=subset,folds=folds,excluded=absent)))
    print(len(subset),len(valid),len(absent),sha(path))
if __name__=='__main__':main()
