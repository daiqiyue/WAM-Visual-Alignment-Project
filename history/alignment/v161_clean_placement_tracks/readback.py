"""Check how much the clean placement endpoint varies beyond task and robot pose."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

import numpy as np

from v6.data import Windows
from v33.common import now, sha, write
from v128_clean_motion_prior.retrieval import motion, pose, read_episode
from v137_event_waypoint.mine import fit


BASE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text())


def representatives(rows):
    episodes = {}
    for row in sorted(rows, key=lambda r: (r['episode'], r['anchor'])):
        if len(row['points']) >= 2:
            episodes.setdefault(row['episode'], row)
    return episodes


def features(split, rows):
    data = Windows(split)
    specs = {r['episode_index']: r for r in data.episodes}
    output = []
    for episode, row in rows.items():
        spec = specs[episode]
        assert row['task'] == spec['task_index'] and row['split'] == split
        state, _ = read_episode(data, spec)
        anchor = row['anchor']
        prior = max(0, anchor - 4)
        tasks = np.eye(10)[row['task']]
        inputs = np.r_[tasks, pose(state[anchor:anchor+1])[0], motion(state[[anchor]], state[[prior]])[0],
                       np.asarray(row['anchor_grip_px']) / 256., anchor >= 4]
        current = np.median([p['current_px'] for p in row['points']], axis=0)
        settled = np.median([p['settled_px'] for p in row['points']], axis=0)
        assert ((current > 0) & (current < 256) & (settled > 0) & (settled < 256)).all()
        output.append((episode, row['task'], anchor, inputs, current, settled))
    return output


def run(job):
    fields = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', job, '-o', 'JobID,State,ExitCode'], text=True).strip()
    assert fields == f'{job}|COMPLETED|0:0'
    out = BASE / f'CPU_{job}'
    report = load(out / 'completed.json')
    assert report['original_clean_only'] and report['policy_updates'] == report['new_rollouts'] == 0
    plan = load(out / 'plan.json')
    assert report['plan'] == plan['identity_sha256'] and all(sha(p) == h for p,h in plan['sources'].items())
    source = {split: out / f'{split}.json' for split in ('train', 'validation')}
    selected = {split: representatives(load(path)['rows']) for split,path in source.items()}
    assert not set(selected['train']) & set(selected['validation'])
    assert all(len(v) == report['results'][k]['episodes'] for k,v in selected.items())
    rows = {split: features(split, subset) for split,subset in selected.items()}
    train, val = rows['train'], rows['validation']
    task_landings = defaultdict(list)
    task_shifts = defaultdict(list)
    for _, task, _, _, present, settled in train:
        task_landings[task].append(settled)
        task_shifts[task].append(settled - present)
    covered = [r for r in val if len(task_landings.get(r[1], ())) >= 2]
    predictions = []
    if covered:
        pose_inputs = np.stack([r[3] for r in covered])
        train_inputs = np.stack([r[3] for r in train])
        actual = np.stack([r[5] for r in covered])
        targets = np.stack([r[5] for r in train])
        present = np.stack([r[4] for r in covered])
        truth_current_train = np.stack([r[4] for r in train])
        tasks = [r[1] for r in covered]
        estimates = {
            'task_median': np.stack([np.median(task_landings[k], axis=0) for k in tasks]),
            'pose_task_ridge': fit(train_inputs, targets, pose_inputs),
            'same_object_current_location': present,
            'same_object_current_plus_task_shift': present + np.stack([np.median(task_shifts[k], axis=0) for k in tasks]),
            'pose_task_current_location_ridge': fit(np.column_stack((train_inputs, truth_current_train / 256.)), targets,
                                                     np.column_stack((pose_inputs, present / 256.))),
        }
        errors = {key: np.linalg.norm(pred - actual, axis=1).tolist() for key,pred in estimates.items()}
        for i, (episode, task, anchor, _, current, settled) in enumerate(covered):
            predictions.append(dict(episode=episode, task=task, anchor=anchor, current=current.tolist(), settled=settled.tolist(),
                                    error_px={key: values[i] for key,values in errors.items()}))
    result = dict(utc=now(), label_job=job, counts={split:len(v) for split,v in rows.items()}, covered_validation=len(covered),
                  unsupported_by_train=[r[0] for r in val if len(task_landings.get(r[1], ())) < 2],
                  mean_error_px={k:mean(v) for k,v in errors.items()} if covered else {}, event_predictions=predictions,
                  image_track_origin_used_only_for_oracle_reference=True, post_release_rgb_never_in_features=True,
                  original_clean_only=True, gpu_count=0, new_rollouts=0,
                  sources={str(p):sha(p) for p in (*source.values(),out/'plan.json',out/'completed.json',Path(__file__))})
    target = BASE / 'visual_target_readback.json'
    assert not target.exists()
    write(target, result)
    print(result['counts'], result['covered_validation'], result['mean_error_px'], flush=True)


if __name__ == '__main__':
    run(sys.argv[1])
