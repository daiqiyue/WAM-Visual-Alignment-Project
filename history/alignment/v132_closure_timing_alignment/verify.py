"""Independently compare the complete visual readouts against the locked pose control."""

import os
from pathlib import Path

import numpy as np

from v33.common import now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe

from .probe import BASE, FEATURES, PLAN, TARGETS, read


def evaluate(rows, scores, indices):
    assert np.all(np.isfinite(scores[indices]))
    base = scores[:, 0] > 0
    result = {}
    episode = np.array([r['positive']['episode_index'] for r in rows])
    clusters = [indices[episode[indices]==ep] for ep in sorted(set(episode[indices]))]
    gen = np.random.default_rng(132)
    draws = gen.integers(len(clusters), size=(2000, len(clusters)))
    for i, key in enumerate(FEATURES):
        outcome = scores[:, i] > 0
        delta = outcome.astype(int)-base.astype(int)
        by_episode = np.array([delta[cluster].mean() for cluster in clusters])
        resampled = by_episode[draws].mean(axis=1)
        result[key] = dict(n=len(indices), correct=int(outcome[indices].sum()),
                           wins=int((delta[indices]>0).sum()), losses=int((delta[indices]<0).sum()),
                           episode_equal_difference_pp=float(100*by_episode.mean()),
                           episode_cluster_interval_pp=(100*np.quantile(resampled,[.025,.975])).tolist())
    return result


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    job = read(BASE/'submission.json')['job']
    state, exit_code = observe(job)
    if (state, exit_code)!=('COMPLETED','0:0'):
        write(BASE/f'verification_terminal_{job}.json', dict(utc=now(), job=job, status=state, exit=exit_code))
        return
    target, plan = read(TARGETS), read(PLAN)
    src = BASE/f'GPU_{job}/completed.json'
    seen = read(src)
    assert seen['status']=='completed_native_closure_readout_probe' and seen['job']==job
    assert seen['plan_sha256']==plan['identity_sha256'] and seen['fit_pairs']==len(plan['train'])==308
    assert not seen['Plus_data_used'] and seen['model_updates']==seen['new_rollouts']==0
    assert seen['validation_index']==plan['validation'] and seen['validation_pairs']==376
    lock = BASE/'tighter_pose_secondary_lock.json'
    secondary = read(lock)
    assert secondary['protocol_sha256']==sha(PLAN) and secondary['targets_sha256']==sha(TARGETS)
    assert secondary['all_validation_indices']==plan['validation']
    current = BASE/'proprio_only_reference.json'
    ref = read(current)
    assert ref['base_plan_sha256']==sha(PLAN) and ref['targets_sha256']==sha(TARGETS)
    assert seen['result']['proprio']['correct']==ref['pose_pairwise_correct']
    rows = target['validation']
    scores = np.column_stack([seen['result'][key]['margins'] for key in FEATURES])
    assert scores.shape==(376,len(FEATURES))
    all_cases = np.asarray(plan['validation'],dtype=int)
    close = np.asarray(secondary['selected_validation_indices'],dtype=int)
    result = dict(utc=now(), GPU_job=job, GPU_receipt_sha256=sha(src), status='independent_readouts_verified',
                  entire_validation=evaluate(rows,scores,all_cases), closer_pose=evaluate(rows,scores,close),
                  scope='clean-only mechanism diagnosis; no control outcomes',
                  source={str(p):sha(p) for p in (PLAN,TARGETS,lock,current)})
    write(BASE/'verified_readouts.json',result)
    print(result['entire_validation'],result['closer_pose'],flush=True)


if __name__=='__main__':
    main()
