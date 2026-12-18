"""Evaluate four frozen readouts on the fixed held-out clean motion windows."""

from collections import defaultdict
from math import dist, isfinite
from statistics import mean
import sys

from v33.common import now, sha, write
from v166_clean_object_motion_readout.audit import auc,interval
from v166_clean_object_motion_readout.probe import slurm_done
from .probe import BASE, MODELS, PLAN, read


def errors(truth, predictions, examples):
    moving, still=defaultdict(list),defaultdict(list)
    probabilities=[]
    for y,q,item in zip(truth,predictions,examples,strict=True):
        assert len(y)==len(q)==4 and item['moves']==bool(y[3]) and all(isfinite(v) for v in q)
        ep=item['window']['episode_index']
        (moving if item['moves'] else still)[ep].append(dist(y[:3],q[:3]))
        probabilities.append((q[3],item['moves']))
    by_phase=[{ep:mean(x) for ep,x in table.items()} for table in (moving,still)]
    metric=dict(windows=len(examples),moving_episodes=len(moving),still_episodes=len(still),
                moving_error_m=mean(by_phase[0].values()) if moving else None,still_error_m=mean(by_phase[1].values()) if still else None,
                motion_auc=auc(probabilities),brier=mean((min(1.,max(0.,p))-active)**2 for p,active in probabilities) if probabilities else None)
    return metric,by_phase


def audit(job):
    slurm_done(job); path=BASE/f'GPU_{job}'/'completed.json'; p=read(PLAN);d=read(path)
    assert d['job']==job and d['plan']==p['identity_sha256'] and d['training_original_clean'] and d['weights_unchanged']
    assert all(sha(f)==h for f,h in p['sources'].items()) and d['policy_updates']==d['new_rollouts']==0
    legal={r['object'] for r in p['rows']['train']};expected=[r for r in p['rows']['validation'] if r['object'] in legal]
    assert d['validation']==expected
    groups={}
    for scope in ('all',*(f't{k:02d}' for k in range(10))):
        indices=[i for i,row in enumerate(expected) if scope=='all' or row['group']==scope]
        y=[d['truth'][i] for i in indices]; rows=[expected[i] for i in indices]
        measured={name:errors(y,[d['models'][name][i] for i in indices],rows) for name in MODELS}
        summaries={name:data[0] for name,data in measured.items()};differences={}
        for ref,test in (('pose_linear','reader_linear'),('reader_linear','reader_gated'),('pose_gated','reader_gated')):
            compare={}
            for phase,base,alt in zip(('moving','still'),measured[ref][1],measured[test][1],strict=True):
                assert base.keys()==alt.keys()
                deltas=[alt[k]-v for k,v in base.items()]
                compare[phase]=dict(mean_m=mean(deltas) if deltas else None,episode95_m=interval(deltas),episodes=len(deltas))
            differences[f'{test}_minus_{ref}']=compare
        groups[scope]=dict(metrics=summaries,paired_differences=differences)
    output=BASE/'verified.json';assert not output.exists()
    write(output,dict(job=job,utc=now(),metrics=groups,unavailable_tasks=p['unavailable_tasks'],no_policy_updates=True,
                      original_clean_only=True,new_rollouts=0,source_sha256=sha(path)))
    print(groups['all'],flush=True)


if __name__=='__main__':
    audit(sys.argv[1])
