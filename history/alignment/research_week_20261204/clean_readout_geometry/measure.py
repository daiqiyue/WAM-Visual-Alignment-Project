"""A clean-only scaled Procrustes readout feasibility test. No policy or target weights are saved."""
import csv
from itertools import combinations
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import svd
from scipy.stats import spearmanr

from research_week_20261204.clean_action_information.probe import read, sha, save_csv

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/'clean_action_information'
N=924


def main():
    plan=read(HERE/'plan.json')
    assert all(sha(p)==h for p,h in plan['sources'].items())
    old=read(PRIOR/'plan.json')
    for p in (old['features'],old['readout'],old['windows']):
        assert sha(p)==old['sources'][p]
    samples=read(old['windows'])['samples']
    tasks=np.array([r['spec']['task_index'] for r in samples])
    split=np.array([r['spec']['split'] for r in samples])
    episodes=np.array([r['spec']['episode_index'] for r in samples])
    phases=np.array([r['phase'] for r in samples])
    assert (split[:N]=='train').all() and (split[N:]=='validation').all()
    assert len(set(episodes[:N]))==308 and len(set(episodes[N:]))==71 and not set(episodes[:N])&set(episodes[N:])
    assert len(samples)==1066
    ref=read(HERE.parents[1]/'absolute_kv_teacher_feasibility/CPU_7293658/summary.json')
    with np.load(old['features'],allow_pickle=False) as f:
        teachers=f['teacher_mean'].astype(np.float64)
        natives=f['native_mean'].transpose(0,2,1,3,4).reshape(len(samples),2,-1).astype(np.float64)
    pairs=[(i,j) for i,j in combinations(range(N,len(samples)),2) if tasks[i]==tasks[j] and phases[i]==phases[j] and episodes[i]!=episodes[j]]
    assert pairs and len({tasks[i] for i,j in pairs})==10
    metrics=[];pair_rows=[];window_rows=[]
    with np.load(old['readout'],allow_pickle=False) as fit:
        for v,view in enumerate(('external','wrist')):
            k=f'view{v}_'
            x=(teachers[:,v]-fit[k+'task_x'][tasks])/fit[k+'x_scale']
            y=(natives[:,v]-fit[k+'task_y'][tasks])/fit[k+'y_scale']
            xt,yt=x[:N],y[:N]
            # Rectangular orthogonal Procrustes on the clean cross-covariance's supported directions.
            u,s,vt=svd(xt.T@yt,full_matrices=False,check_finite=True)
            tol=np.finfo(np.float64).eps*max(x.shape[1],y.shape[1])*s[0]
            rank=int(np.count_nonzero(s>tol))
            assert 0<rank<=N-10
            u,vt=u[:,:rank],vt[:rank]
            np.testing.assert_allclose(u.T@u,np.eye(rank),atol=1e-10)
            np.testing.assert_allclose(vt@vt.T,np.eye(rank),atol=1e-10)
            projected_x=x@u
            alpha=s[:rank].sum()/np.square(projected_x[:N]).sum()
            assert alpha>0
            scaled=alpha*projected_x@vt
            ridge=x@fit[k+'coef']
            base=np.square(y[N:]).mean(-1)
            rr=np.square(y[N:]-ridge[N:]).mean(-1)
            pp=np.square(y[N:]-scaled[N:]).mean(-1)
            old_view=next(r for r in ref['views'] if r['view']==view)
            assert abs(rr.mean()-old_view['teacher_MSE'])<1e-10 and abs(base.mean()-old_view['task_mean_MSE'])<1e-10
            for a,i in enumerate(range(N,len(samples))):
                window_rows.append(dict(view=view,episode=episodes[i],task=tasks[i],phase=phases[i],ridge=rr[a],scaled_orthogonal=pp[a],task_mean=base[a]))
            dist=[]
            for i,j in pairs:
                norm=lambda a:float(np.linalg.norm(a[i]-a[j]))
                dx,dp,dr=norm(x),norm(scaled),norm(ridge)
                assert dx>0 and np.isclose(dp,alpha*norm(projected_x),rtol=1e-11)
                dist.append((dx,dr,dp))
                pair_rows.append(dict(view=view,task=tasks[i],phase=phases[i],episode_i=episodes[i],episode_j=episodes[j],
                                      input_distance=dx,ridge_distance=dr,scaled_orthogonal_distance=dp,
                                      supported_input_fraction=dp/(alpha*dx)))
            dx,dr,dp=np.transpose(dist)
            eps=episodes[N:]
            metrics.append(dict(view=view,supported_rank=rank,input_dimensions=x.shape[1],output_dimensions=y.shape[1],
                                global_scale=alpha,task_MSE=base.mean(),ridge_MSE=rr.mean(),scaled_orthogonal_MSE=pp.mean(),
                                episodes_better_than_task=sum(pp[eps==e].mean()<base[eps==e].mean() for e in set(eps)),
                                episodes_better_than_ridge=sum(pp[eps==e].mean()<rr[eps==e].mean() for e in set(eps)),
                                heldout_pairs=len(pairs),median_fraction_input_distance_supported=np.median(dp/(alpha*dx)),
                                input_ridge_distance_spearman=spearmanr(dx,dr).statistic,
                                input_scaled_orthogonal_distance_spearman=spearmanr(dx,dp).statistic))
    out=HERE/('CPU_'+os.environ['SLURM_JOB_ID'])
    out.mkdir()
    for filename,data in [('validation.csv',window_rows),('distances.csv',pair_rows),('summary.csv',metrics)]:
        save_csv(out/filename,data)
    (out/'completed.json').write_text(json.dumps(dict(plan_sha256=sha(HERE/'plan.json'),clean_train=924,clean_validation=142,
        train_episodes=308,validation_episodes=71,Plus_inputs=0,policy_updates=0,persisted_readout_weights=False,
        output_sha256={p.name:sha(p) for p in out.glob('*.csv')}),indent=2))
    print(metrics,flush=True)


if __name__=='__main__':
    main()
