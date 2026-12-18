"""Independently check the fitted candidate on the locked clean holdout."""

import os
from statistics import mean

import numpy as np

from v33.common import now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe

from .screen import BASE, BOUND, PLAN, RANK, read


def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    job=read(BASE/'submission.json')['job']
    observed=observe(job)
    if observed!=('COMPLETED','0:0'):
        write(BASE/f'terminal_{job}.json',dict(utc=now(),job=job,slurm_state=observed))
        return
    source=BASE/f'GPU_{job}/completed.json';receipt=read(source);p=read(PLAN)
    assert receipt['job']==job and receipt['status']=='completed_clean_wrist_subspace_screen'
    assert receipt['plan_sha256']==p['identity_sha256'] and receipt['model_weight_updates']==receipt['new_rollouts']==0
    assert receipt['moments_fitted_with_all_308_clean_episodes'] and not receipt['shared_written']
    assert len(receipt['fit_eigenvalues'])==RANK and receipt['radius']>0
    rows=receipt['rows'];assert [r['index'] for r in rows]==p['validation'] and len(rows)==142
    assert len({r['episode'] for r in rows})==71 and all(0<=r['alpha']<=BOUND for r in rows)
    assert all(r['features_changed'] or not r['action_changed'] for r in rows)
    measured={k:mean(r[k] for r in rows) for k in receipt['scores']}
    assert measured==receipt['scores'] and all(np.isfinite(x) for x in measured.values())
    relative={k:100*(measured[f'guard_{k}']/measured[f'native_{k}']-1) for k in ('MAE','first4')}
    changed=sum(r['action_changed'] for r in rows)
    result=dict(utc=now(),job=job,qualified_clean=(max(relative.values())<=3 and changed>0),
                scores=measured,relative_clean_MAE_percent=relative,changed_actions=changed,
                nonzero_shrink=sum(r['alpha']>0 for r in rows),realized_features=sum(r['features_changed'] for r in rows),
                scope='clean offline screen; no policy or OOD rollouts',receipt_sha256=sha(source),plan_sha256=sha(PLAN))
    write(BASE/'verified_clean_screen.json',result)
    print({k:v for k,v in result.items() if k not in ('receipt_sha256','plan_sha256')},flush=True)


if __name__=='__main__':
    run()
