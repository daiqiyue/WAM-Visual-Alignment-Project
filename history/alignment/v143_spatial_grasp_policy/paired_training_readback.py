"""Audit matched observed training losses without treating them as validation."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean


BASE=Path(__file__).resolve().parent
ARMS=('detached','aligned')
LOSSES=('action','auxiliary','video')


def source_rows(job,arm,count):
    path=BASE/'production'/arm/f'GPU_{job}'/'updates.jsonl'
    with path.open('rb') as stream:
        prefix=[stream.readline() for _ in range(count)]
    assert all(line.endswith(b'\n') for line in prefix),path
    return [json.loads(line) for line in prefix],dict(file=str(path),prefix_sha256=hashlib.sha256(b''.join(prefix)).hexdigest())


def summarize(a,b):
    outcome={}
    for field in LOSSES:
        assert all((x[field] is None)==(y[field] is None) for x,y in zip(a,b,strict=True))
        pairs=[(x[field],y[field]) for x,y in zip(a,b,strict=True) if x[field] is not None]
        if pairs:
            old,new=zip(*pairs,strict=True)
            outcome[field]=dict(samples=len(pairs),detached=mean(old),aligned=mean(new),
                                aligned_minus_detached=mean(y-x for x,y in pairs),
                                aligned_lower=sum(y<x for x,y in pairs))
    return outcome


def main(count):
    assert count>0 and count%250==0
    jobs=json.loads((BASE/'production/submission.json').read_text())['jobs']
    samples,evidence=zip(*(source_rows(jobs[name],name,count) for name in ARMS),strict=True)
    a,b=samples
    assert [(x['step'],x['key']) for x in a]==[(x['step'],x['key']) for x in b]
    assert [x['step'] for x in a]==list(range(5001,5001+count))
    plan=json.loads((BASE/'plan.json').read_text())
    for row,spec in zip(a, plan['schedule'][:count],strict=True):
        w=spec['window']
        assert row['key']==f"episode{w['episode_index']}:frame{w['frame']}"
        assert (row['auxiliary'] is not None)==(spec['label'] is not None)
    groups=[]
    for k in range(0,count,250):
        groups.append(dict(cumulative_steps=[5001+k,5250+k], losses=summarize(a[k:k+250],b[k:k+250])))
    result=dict(scope='matched retained training samples only, no held-out accuracy or new rollout',
                total_updates_per_arm=count, unique_windows=len({x['key'] for x in a}),
                unique_episodes=len({x['key'].split(':')[0] for x in a}),
                source_prefixes=dict(zip(ARMS,evidence,strict=True)), losses=summarize(a,b), groups=groups)
    path=BASE/f'training_prefix_{count:05d}.json'
    with path.open('x') as stream:
        json.dump(result,stream,indent=2);stream.write('\n')
    print(result['unique_episodes'],result['losses'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('count',type=int)
    main(parser.parse_args().count)
