"""Read back exact onset pair comparisons without claiming independent windows."""
from statistics import mean
import sys

from v33.common import now,sha,write
from v166_clean_object_motion_readout.probe import slurm_done

from .mine import BASE,FIELDS,PLAN,read
from .probe import NAMES


def verify(job):
    slurm_done(job);plan=read(PLAN);path=BASE/f'GPU_{job}'/'completed.json';actual=read(path)
    assert actual['job']==job and actual['plan']==plan['identity_sha256'] and actual['weights_unchanged'] and actual['original_clean_only']
    assert actual['policy_updates']==actual['new_rollouts']==0 and all(sha(p)==h for p,h in plan['sources'].items())
    validation=plan['rows']['validation'];p=actual['probabilities'];result={}
    all_tasks=sorted({r['first']['window']['task_index'] for r in validation})
    for r in validation:
        a,b=r['first'],r['second'];assert a['onset']!=b['onset'] and b['onset']==r['second_onset']
        assert a['object']==b['object'] and a['window']['task_index']==b['window']['task_index']
        assert all(v['window']['split']=='validation' and v['previous_displacement_m']<=.01 for v in (a,b))
        assert all(0<=r['match'][k]<=plan['limits'][k] for k in FIELDS)
    for bucket in ['all','same_episode',*all_tasks]:
        ids=[i for i,row in enumerate(validation) if bucket=='all' or row['first']['window']['task_index']==bucket or
             (bucket=='same_episode' and row['first']['window']['episode_index']==row['second']['window']['episode_index'])]
        if not ids:continue
        by_model={}
        for name in NAMES:
            assert len(p[name])==len(validation) and all(0<=q<=1 for q in p[name])
            truth=[validation[i]['second_onset'] for i in ids];pred=[p[name][i] for i in ids]
            correct=[.5 if d==.5 else float((d>.5)==t) for d,t in zip(pred,truth,strict=True)]
            by_model[name]=dict(correct=sum(correct),accuracy=mean(correct),brier=mean((d-t)**2 for d,t in zip(pred,truth,strict=True)))
        result[bucket]=dict(pairs=len(ids),models=by_model)
    out=BASE/'verified.json'; assert not out.exists()
    write(out,dict(utc=now(),job=job,coverage=plan['metrics'],scores=result,policy_updates=0,new_rollouts=0,
      originally_clean=True,source_sha256=sha(path),scope='matched clean diagnostics; repeated demonstrations possible; no causal or OOD conclusion'))
    print(result['all'],flush=True)


if __name__=='__main__':verify(sys.argv[1])
