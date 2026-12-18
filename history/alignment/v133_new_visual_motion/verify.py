"""Verify the frozen visual-motion readouts and episode-level paired changes."""

import os

import numpy as np

from v33.common import now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe

from .probe import ARMS, BASE, PLAN, TARGETS, average_precision, measure, read


def verify(job):
    assert observe(job)==('COMPLETED','0:0')
    source=BASE/f'GPU_{job}/completed.json'
    p=read(PLAN)
    r=read(source)
    assert r['job']==job and r['plan_sha256']==p['identity_sha256']
    assert r['status']=='clean_visual_motion_readouts_completed' and r['frozen_model']
    assert r['policy_updates']==r['scored_rollouts']==0 and not r['shared_assets_written']
    assert r['heldout_rows']==p['validation']
    cases=[readout for readout in read(TARGETS)['validation'] if readout['index'] in p['validation']]
    assert [x['index'] for x in cases]==p['validation'] and len(cases)==142
    mask=np.asarray([x['past_quiet'] for x in cases],dtype=bool)
    truth=np.asarray([x['future_motion'] for x in cases],dtype=bool)
    episodes=np.asarray([x['episode_index'] for x in cases])
    active=(truth&mask).any(axis=1)
    assert active.sum()==79 and len(set(episodes))==71
    metrics, frame_ap, frame_hits = {}, {}, {}
    for arm in ARMS:
        score=np.asarray(r['result'][arm]['maps'])
        assert score.shape==truth.shape and np.isfinite(score).all()
        metrics[arm]=measure(truth,mask,score)
        assert metrics[arm]==r['result'][arm]['metrics']
        ranked=[a[m][np.argsort(-v[m],kind='stable')] for a,m,v in zip(truth[active],mask[active],score[active],strict=True)]
        frame_ap[arm]=np.asarray([average_precision(x) for x in ranked])
        frame_hits[arm]=np.asarray([x[:3].any() for x in ranked])
    active_episodes=episodes[active]
    per_episode=[np.where(active_episodes==ep)[0] for ep in sorted(set(active_episodes))]
    rng=np.random.default_rng(133)
    random_indices=rng.integers(len(per_episode),size=(2000,len(per_episode)))
    paired={}
    for arm in ARMS[1:]:
        diff=frame_ap[arm]-frame_ap[ARMS[0]]
        gap=np.asarray([diff[i].mean() for i in per_episode])
        wins=frame_hits[arm].astype(int)-frame_hits[ARMS[0]].astype(int)
        paired[arm]=dict(win_frames=int((wins>0).sum()),loss_frames=int((wins<0).sum()),
                         episode_balanced_AP_gain_pp=float(100*gap.mean()),
                         episode_cluster_interval_pp=(100*np.quantile(gap[random_indices].mean(axis=1),[.025,.975])).tolist())
    return dict(utc=now(),GPU_job=job,independently_verified=True,heldout_episode_count=71,
                active_episodes=len(per_episode),metrics=metrics,paired_vs_nonvisual=paired,
                source_sha256={str(x):sha(x) for x in (source,PLAN,TARGETS)},
                scope='clean readout of pixel motion novelty; no evidence of contacts or new policy success')


if __name__=='__main__':
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    handle=read(BASE/'probe_submission.json')['job']
    state,code=observe(handle)
    if (state,code)==('COMPLETED','0:0'):
        result=verify(handle)
        write(BASE/'verified_readout.json',result)
        print(result['paired_vs_nonvisual'],flush=True)
    else:
        write(BASE/f'terminal_{handle}.json',dict(utc=now(),gpu=handle,state=state,exit_code=code))
