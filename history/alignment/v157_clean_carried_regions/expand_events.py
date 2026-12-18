"""Measure coverage for subsequent clean grasp events, reusing verified first events."""

from collections import Counter
import json
import os
from pathlib import Path

import cv2

from v6.data import Windows
from v33.common import ROOT, digest, now, sha, write

from .mine import BASE, GEOMETRY, LABEL, inspect, model_fixture, set_hand


def read(path):
    return json.loads(path.read_text())


def coverage(rows):
    labelled = [r for r in rows if r['points']]
    tasks = Counter(r['task'] for r in labelled)
    by_task = {task: len({r['episode'] for r in labelled if r['task'] == task}) for task in sorted(tasks)}
    return dict(events=len(rows), distinct_episodes=len({r['episode'] for r in rows}),
                labelled_events=len(labelled), labelled_episodes=sum(by_task.values()),
                labelled_events_by_task=dict(sorted(tasks.items())), labelled_episodes_by_task=by_task,
                points=sum(len(r['points']) for r in labelled))


def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and os.environ['MUJOCO_GL'] == 'disable'
    cv2.setNumThreads(1)
    verified = BASE / 'verified.json'
    original = BASE / f"CPU_{read(verified)['cpu_job']}" / 'completed.json'
    assert sha(original) == read(verified)['receipt_sha256']
    initial = read(original)
    labels, geometry = read(LABEL), read(GEOMETRY)
    assert labels['clean_only'] and not labels['Plus_data_read'] and not geometry['used_Plus']
    selected, reused = {}, {}
    for split in ('train', 'validation'):
        reused[split] = {(r['episode'], r['anchor']): r for r in initial['rows'][split]}
        selected[split] = sorted((r for r in labels['per_event'][split] if r['large_lift_and_retained_aperture']),
                                 key=lambda r: (r['episode'], r['anchor']))
        keys = {(r['episode'], r['anchor']) for r in selected[split]}
        assert len(keys) == len(selected[split]) and reused[split].keys() <= keys
    assert not {r['episode'] for r in selected['train']} & {r['episode'] for r in selected['validation']}
    sources = (Path(__file__), BASE / 'mine.py', verified, original, LABEL, GEOMETRY, ROOT / 'dataset_split_v3.json')
    plan = dict(utc=now(), sources={str(p): sha(p) for p in sources}, original_clean_only=True,
                selection='all existing sustained closed, retained aperture and lifted events in each split',
                cases={s: [[r['episode'], r['anchor']] for r in rows] for s, rows in selected.items()})
    plan['identity_sha256'] = digest(plan)
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'EXPAND_{job}'
    out.mkdir()
    write(out / 'plan.json', plan)
    result = {}
    env, _ = model_fixture()
    try:
        sim = env.sim
        joints = set_hand(sim)
        rotation = sim.data.body_xmat[sim.model.body_name2id('robot0_right_hand')].reshape(3, 3).copy()
        tip = sim.data.site_xpos[sim.model.site_name2id('gripper0_grip_site')].copy()
        for split, events in selected.items():
            data = Windows(split)
            episodes = {r['episode_index']: r for r in data.episodes}
            added, all_rows = [], []
            for row in events:
                key = (row['episode'], row['anchor'])
                if key in reused[split]:
                    all_rows.append(reused[split][key])
                    continue
                spec = episodes[row['episode']]
                external = geometry['camera_calibration'][spec['instruction']]['geometry']['external']
                tracked = inspect(data, spec, row, external, (sim, joints, tip, rotation))
                assert tracked['split'] == split and (tracked['episode'], tracked['anchor']) == key
                added.append(tracked)
                all_rows.append(tracked)
            prior = list(reused[split].values())
            stats = {name: coverage(rows) for name, rows in (('first', prior), ('additional', added), ('combined', all_rows))}
            result[split] = dict(stats=stats, rows=all_rows)
            print(split, stats, flush=True)
    finally:
        env.close()
    write(out / 'completed.json', dict(utc=now(), cpu_job=job, plan=plan['identity_sha256'], only_original_clean=True,
          new_policy_updates=0, new_rollouts=0, results=result))


if __name__ == '__main__':
    run()
