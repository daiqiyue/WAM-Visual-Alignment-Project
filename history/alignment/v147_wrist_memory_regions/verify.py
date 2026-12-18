"""Verify exact endpoints and characterize where the recorded background shift acts."""

from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


BASE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    reg=read(BASE/'submission.json');job=reg['GPU_job']
    status=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobID,State,ExitCode,ElapsedRaw'],text=True).strip().split('|')
    assert status[:3]==[job,'COMPLETED','0:0']
    p=read(BASE/'plan.json');assert p['job']==reg['CPU_job'] and p['development_only']
    assert all(sha(Path(k))==v for k,v in p['sources'].items())
    origins=read(BASE.parent/'v116_view_intervention/plan.json')
    proof=BASE/f'GPU_{job}/completed.json';result=read(proof)
    out=proof.with_name('pairs.jsonl')
    assert result['paired_actions_sha256']==sha(out) and result['plan_sha256']==p['identity_sha256']
    assert result['weights_unchanged'] and result['policy_updates']==result['rollouts']==0 and result['tested_pairs']==40
    assert result['checkpoint']==origins['checkpoint_sha256'] and origins['identity_sha256']==p['source_plan']
    with out.open() as stream:
        rows=[json.loads(x) for x in stream]
    rms={k:[] for k in p['conditions']};full={k:[] for k in p['conditions']}
    for row,spec in zip(rows,p['frozen_cases'],strict=True):
        for field in ('case_id','clean_case_id','task_index'):assert spec[field]==row[field]
        actions={name:np.array(a,dtype=row['dtypes'][name]) for name,a in row['actions'].items()}
        assert set(actions)==set(p['conditions'])
        assert all(a.shape==(8,7) and np.isfinite(a).all() for a in actions.values())
        for k,source in (('clean',row['clean_case_id']),('ood',row['case_id'])):
            assert hashlib.sha256(actions[k].tobytes()).hexdigest()==origins['cases'][source]['first_action_sha256']
        for name,a in actions.items():
            difference=a-actions['clean']
            rms[name].append(float(np.sqrt(np.mean(difference[:4,:3]**2))))
            full[name].append(float(np.sqrt(np.mean(difference[:,:3]**2))))
    terms={name:dict(near_clean_first4_xyz_median=float(np.median(rms[name])), full8_xyz_median=float(np.median(full[name])),
                     cases_improved_vs_ood=int((np.array(rms[name])<rms['ood']).sum()), tokens_from_clean=len(p['masks'][name]))
           for name in p['conditions']}
    task=np.array([r['task_index'] for r in rows]);ids=np.unique(task);assert len(ids)==10
    rng=np.random.default_rng(147);draw=rng.integers(len(ids),size=(12000,len(ids)))
    contrasts={}
    for a,b in (('wrist_current_near','wrist_current_far'),('wrist_future_near','wrist_future_far'),
                ('wrist_current','wrist_future'),('wrist_both','external_both')):
        difference=np.array(rms[a])-np.array(rms[b]);by_task=np.array([difference[task==key].mean() for key in ids])
        contrasts[f'{a}_vs_{b}']=dict(difference=float(difference.mean()),wins=int((difference<0).sum()),
                                      interval_per_task=np.quantile(by_task[draw].mean(1),[.025,.975]).tolist())
    summary=dict(utc=datetime.now(timezone.utc).isoformat(),job=job,allocated_gpu_seconds=int(status[3]),cases=40,
                 scope='privileged same-state exposed backgrounds used only for a first-action diagnostic; no new rollout or fitting',
                 metrics=terms,contrasts=contrasts,primary='first four simulation action commands, XYZ RMS to matched original clean',
                 evidence={str(f):sha(f) for f in (BASE/'plan.json',proof,out)},policy_updates=0,rollouts=0)
    with (BASE/'verified.json').open('x') as stream:
        json.dump(summary,stream,indent=2);stream.write('\n')
    print(terms,contrasts,flush=True)


if __name__=='__main__':
    main()
