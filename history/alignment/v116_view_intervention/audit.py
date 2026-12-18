"""Recompute first-action effects from measured arrays and the frozen references."""
from argparse import ArgumentParser
from collections import Counter
import csv
import json
import os
from statistics import median

import numpy as np

from expanded_plus.environment import hash_array
from v33.common import now, sha, write
from .common import BASE, CATEGORIES, CONDITIONS, checked, read


def deviation(value, anchor):
    delta = value - anchor
    grip = np.not_equal(value[:, 6] < .5, anchor[:, 6] < .5)
    return dict(translation=float(np.sqrt(np.mean(delta[:, :3] ** 2))),
                rotation=float(np.sqrt(np.mean(delta[:, 3:6] ** 2))),
                gripper=int(grip.sum()))


def summarize(rows, category):
    group = [r for r in rows if r['category'] == category]
    if not group:
        return dict(category=category, pairs=0, medians=None)
    result = dict(category=category, pairs=len(group), historical_OOD_successes=sum(r['source_success'] for r in group),
                  both_images_different=sum(not r['external_identical'] and not r['wrist_identical'] for r in group),
                  medians={}, positive_recovery_count={})
    for metric in ('translation', 'rotation', 'gripper'):
        result['medians'][metric] = {name: median(r[f'{name}_{metric}'] for r in group)
                                      for name in ('ood', 'restore_external', 'restore_wrist')}
        result['positive_recovery_count'][metric] = {name: sum(r[f'{name}_{metric}'] < r[f'ood_{metric}'] for r in group)
                                    for name in ('restore_external', 'restore_wrist')}
    return result


def main(gpu_job):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    plan = checked()
    folder = BASE / 'runs' / gpu_job
    state = read(folder / 'status.json')
    assert state['status'] == 'completed_intact_views_replayed' and state['plan_sha256'] == plan['identity_sha256']
    assert state['checkpoint_sha256'] == plan['checkpoint_sha256'] and not state['model_weights_changed']
    assert state['GPU_job'] == gpu_job and state['training_updates'] == state['new_rollouts'] == 0
    trace = folder / 'pairs.jsonl'
    assert sha(trace) == state['pairs_sha256']
    expected = [row for row in plan['pairs'] if row['exact_physical_pair']]
    with trace.open() as stream:
        raw = [json.loads(line) for line in stream]
    assert len(raw) == len(expected) == state['exact_pairs_finished']
    assert len({r['case_id'] for r in raw}) == len(raw)
    rows = []
    for pair, r in zip(expected, raw):
        assert {k: r[k] for k in pair} == pair
        acts = {name: np.asarray(r['actions'][name], dtype=r['dtypes'][name]) for name in CONDITIONS}
        assert all(x.shape == (8, 7) and np.isfinite(x).all() for x in acts.values())
        clean = plan['cases'][r['clean_case_id']]
        ood = plan['cases'][r['case_id']]
        assert hash_array(acts['clean']) == clean['first_action_sha256']
        assert hash_array(acts['ood']) == ood['first_action_sha256']
        assert r['source_success'] == ood['policy_success'] and r['clean_source_success'] == clean['policy_success']
        flags = r['identical_camera']
        assert flags['external'] == (clean['canonical']['image_sha256'] == ood['canonical']['image_sha256'])
        assert flags['wrist'] == (clean['canonical']['wrist_sha256'] == ood['canonical']['wrist_sha256'])
        if flags['wrist']:
            assert np.array_equal(acts['restore_wrist'], acts['ood']) and np.array_equal(acts['restore_external'], acts['clean'])
        if flags['external']:
            assert np.array_equal(acts['restore_external'], acts['ood']) and np.array_equal(acts['restore_wrist'], acts['clean'])
        deltas = {name+'_'+key: value for name in ('ood', 'restore_external', 'restore_wrist')
                  for key, value in deviation(acts[name], acts['clean']).items()}
        rows.append(dict(case_id=r['case_id'], clean_case_id=r['clean_case_id'], category=r['category'],
                         task_index=r['task_index'], source_success=r['source_success'],
                         clean_source_success=r['clean_source_success'], external_identical=flags['external'],
                         wrist_identical=flags['wrist'], **deltas))
    dst = BASE / 'results'
    dst.mkdir(exist_ok=False)
    csv_path = dst / 'first_actions.csv'
    with csv_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    excluded = Counter(r['category'] for r in plan['pairs'] if not r['exact_physical_pair'])
    report = [summarize(rows, category) for category in CATEGORIES]
    write(dst / 'summary.json', dict(status='verified_single_view_first_action_intervention', UTC=now(),
          CPU_job=os.environ['SLURM_JOB_ID'], GPU_job=gpu_job, checkpoint_sha256=plan['checkpoint_sha256'],
          exact_pairs=len(rows), excluded_non_exact_pairs=dict(excluded), new_closedloop_scores=0, optimizer_updates=0,
          actor_trace_sha256=sha(trace), table_sha256=sha(csv_path), categories=report,
          scope='Pure initial-observation intervention on old exposed dev pairs; clean camera was privileged only for diagnostic.'))
    print(report, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('gpu_job')
    args = parser.parse_args()
    assert args.gpu_job.isdecimal()
    main(args.gpu_job)
