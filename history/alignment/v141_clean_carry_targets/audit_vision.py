"""Recompute the fixed readout and inspect the dependence between matched pairs."""

from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
import subprocess

import numpy as np

from v33.common import digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v141_clean_carry_targets.pose_probe import BASE, LABEL, PROOF, contrast


def main():
    submission=read(BASE/'vision_submission.json');job=submission['job']
    assert subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','State,ExitCode'],text=True).strip()=='COMPLETED|0:0'
    plan_file=BASE/'vision_plan.json';plan=read(plan_file)
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})==submission['plan']
    assert all(sha(path)==value for path,value in plan['source'].items())
    raw=BASE/f'GPU_{job}'/'completed.json';result=read(raw)
    assert result['plan_sha256']==plan['identity_sha256'] and result['weights_identical']
    assert result['policy_updates']==result['rollouts']==result['Plus_frames']==0
    label=read(LABEL); pose=read(PROOF)
    val=label['per_event']['validation']; pairs=label['metrics']['validation']['nearest_opposite_pairs']
    assert len(val)==124 and len(pairs)==34 and len({row['episode'] for row in val})==71
    assert [[r['episode'],r['anchor']] for r in val]==plan['validation']
    assert all(r['positive_episode']!=r['negative_episode'] for r in pairs)
    differences={}; rows=[]
    modes={name:v['heldout_pose_scores'] for name,v in result['results'].items()}
    modes['task_elapsed']=pose['metrics']['task_elapsed']['heldout_pose_scores']
    for arm,scores in modes.items():
        a=np.array(scores)
        original = result['results'][arm] if arm!='task_elapsed' else pose['metrics']['task_elapsed']
        assert contrast(val,a,pairs)==original
    positives={(r['positive_episode'],r['positive_anchor']) for r in pairs}
    negatives={(r['negative_episode'],r['negative_anchor']) for r in pairs}
    observations={(r['episode'],r['anchor']):idx for idx,r in enumerate(val)}
    assert len(observations)==len(val) and len(positives)==len(pairs)
    for r in pairs:
        good=(r['positive_episode'],r['positive_anchor']); bad=(r['negative_episode'],r['negative_anchor'])
        assert val[observations[good]]['task']==val[observations[bad]]['task']==r['task']
        row=dict(**r,sign={})
        for arm,v in modes.items():
            difference=v[observations[good]]-v[observations[bad]]
            assert isfinite(difference)
            row['sign'][arm]=1 if difference>0 else (0 if difference==0 else -1)
        rows.append(row)
    per_task=defaultdict(list); per_negative=defaultdict(list)
    for row in rows:
        per_task[row['task']].append(row)
        per_negative[(row['negative_episode'],row['negative_anchor'])].append(row)
    for group,scopes in [('task',per_task),('negative_anchor',per_negative)]:
        differences[group]={}
        for name,x in scopes.items():
            differences[group][str(name)]=dict(pairs=len(x),wins={arm:sum(r['sign'][arm]==1 for r in x) for arm in modes},
                                              ties={arm:sum(r['sign'][arm]==0 for r in x) for arm in modes})
    out=BASE/'verified_vision_readout.json';assert not out.exists()
    summary={name:{k:v for k,v in score.items() if k!='heldout_pose_scores'} for name,score in result['results'].items()}
    write(out,dict(utc=now(),status='independent_CPU_recomputed_readout',GPU_job=job,source={str(p):sha(p) for p in (plan_file,raw,LABEL,PROOF,Path(__file__))},
                  results=summary,validation_events=124,pairs=34,distinct_negative_anchors=len(negatives),per_group=differences,rows=rows,
                  raw_weights_unchanged=True,scope='No policy or OOD score. Original plans remain; task and negative-anchor stratifications are descriptive.'))
    for arm in modes:
        avg=lambda key:sum((q['wins'][arm]+q['ties'][arm]*.5)/q['pairs'] for q in differences[key].values())/len(differences[key])
        print(arm,'pair wins',sum(r['sign'][arm]==1 for r in rows),'task macro',round(avg('task'),4),'negative anchor macro',round(avg('negative_anchor'),4))
    print('distinct negative',len(negatives),'counts',Counter(r['task'] for r in pairs))


if __name__=='__main__':
    main()
