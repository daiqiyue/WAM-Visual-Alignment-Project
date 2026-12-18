"""Independently account for frozen wrist prediction error on held clean episodes."""

from pathlib import Path
import subprocess

import numpy as np

from v33.common import digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v142_projected_grasp.pose_action_control import BASE, GEOM, LABEL, joined, summarize_location
from v142_projected_grasp.wrist_readout import ARMS, PLAN


def report(predicted, target, episodes):
    actual={k:7*np.linalg.norm(v-target,axis=1) for k,v in predicted.items()}
    contrasts={}
    for baseline in ('pose','wide_wrist'):
        diff=actual['local_wrist']-actual[baseline]
        values=np.asarray([diff[episodes==ep].mean() for ep in np.unique(episodes)])
        rng=np.random.default_rng(142)
        distribution=values[rng.integers(len(values),size=(10000,len(values)))].mean(1)
        contrasts[baseline]=dict(windows=len(diff),improved_windows=int((diff<0).sum()),
          paired_mean_error_delta=float(values.mean()),improved_episodes=int((values<0).sum()),episodes=len(values),
          descriptive_95=np.quantile(distribution,[.025,.975]).tolist())
    return contrasts


def main():
    dispatch=read(BASE/'wrist_readout_submission.json');job=dispatch['job']
    finished=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','State,ExitCode'],text=True).strip()
    assert finished=='COMPLETED|0:0',finished
    plan=read(PLAN);assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})==dispatch['plan']
    assert all(sha(path)==value for path,value in plan['sources'].items())
    source=BASE/f'WRIST_{job}/completed.json';raw=read(source)
    assert raw['job']==job and raw['plan_sha256']==plan['identity_sha256'] and raw['weights_unchanged']
    assert raw['policy_updates']==raw['rollouts']==0 and raw['only_clean']
    assert raw['training_events']==538 and raw['heldout_events']==124 and raw['validation']==plan['val']
    labels=read(LABEL);geometry=read(GEOM); held,target,_=joined(labels,geometry,'validation')
    assert [[r['episode'],r['anchor']] for r in held]==plan['val']
    episode=np.asarray([r['episode'] for r in held]);assert len(np.unique(episode))==71
    estimates={name:np.asarray(raw['predicted_xy'][name]) for name in ARMS}
    assert all(r.shape==target.shape and np.isfinite(r).all() and (np.abs(r)<=1.).all() for r in estimates.values())
    scores={k:summarize_location(v,target) for k,v in estimates.items()}
    assert scores==raw['scores']
    pose_file=BASE/'pose_action_control.json'; pose_reference=read(pose_file)['locations']['task_elapsed_pose']
    assert abs(scores['pose']['mean_error_tokens']-pose_reference['mean_error_tokens'])<1e-12
    def metrics_without_rows(x):return {k:{m:v for m,v in a.items() if m!='rows'} for k,a in x.items()}
    passed=all(scores['local_wrist'][k]<scores[ref][k] for k in ('mean_error_tokens','median_error_tokens') for ref in ('pose','wide_wrist'))
    assert passed==raw['main_comparison_passed']
    clearance=Path(plan['clearance']); picture=read(clearance)
    hidden={(r['episode'],r['anchor']):r['scores']['close_grip']['blocked_by_gripper'] for r in picture['rows'] if r['split']=='validation'}
    mask=np.array([hidden[r['episode'],r['anchor']] for r in held]); assert int(mask.sum())==49
    strata={'all':np.ones(len(held),bool),'gripper_blocked':mask,'clear_of_gripper':~mask}
    outputs={}
    for name, include in strata.items():
        subset={k:v[include] for k,v in estimates.items()}
        measures={k:summarize_location(v,target[include]) for k,v in subset.items()}
        assert measures==(raw['scores'] if name=='all' else raw['descriptive_by_self_occlusion'][name])
        outputs[name]=dict(errors=metrics_without_rows(measures),contrasts=report(subset,target[include],episode[include]))
    out=BASE/'verified_wrist_readout.json';assert not out.exists()
    write(out,dict(utc=now(),status='independent_CPU_recomputed_wrist_readout',job=job,heldout_events=124,heldout_episodes=71,
        positioning_scope='Frozen clean qualification only; no robot policy outcome. Hand geometry strata are descriptive.',
        source={str(p):sha(p) for p in (source,PLAN,GEOM,LABEL,pose_file,clearance,Path(__file__))},
        main_comparison_passed=passed,analysis=outputs))
    print(outputs,passed,flush=True)


if __name__=='__main__':
    main()
