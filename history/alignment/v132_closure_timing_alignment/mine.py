"""Build clean-only vision targets for demonstrated open-to-close command timing."""

from collections import Counter
import os
from pathlib import Path
from statistics import median

import numpy as np

from v6.data import Windows
from v33.common import ROOT, digest, now, sha, write
from v128_clean_motion_prior.retrieval import pose, read_episode


BASE = Path(__file__).resolve().parent
HORIZON = 24
PRECEDING = 4
FORWARD_HOLD = 4
OFFSETS = (4, 12, 20)
GAP = .1


def label(closed):
    n = len(closed)
    ends = np.flatnonzero(np.diff(np.r_[0, closed.astype(np.int8), 0])).reshape(-1, 2)
    onsets = np.asarray([a for a, b in ends if a >= PRECEDING and b-a >= FORWARD_HOLD and not closed[a-PRECEDING:a].any()], dtype=int)
    offsets = np.searchsorted(onsets, np.arange(n), side='right')
    next_event = np.r_[onsets, np.iinfo(np.int32).max][offsets]
    steps = np.arange(n)
    valid = np.zeros(n, dtype=bool)
    windows = np.lib.stride_tricks.sliding_window_view(closed, PRECEDING)
    valid[PRECEDING-1:] = ~windows.any(axis=-1)
    valid[n-HORIZON-FORWARD_HOLD+1:] = False
    return onsets, valid, next_event-steps


def pack(data, scales=None):
    records, report, fitted = {}, {}, {}
    assert data.stats['mask'][-1] is False or data.stats['mask'][-1] == 0
    assert data.stats['min'][-1] == 0. and data.stats['max'][-1] == 1.
    for task, episodes in data.groups.items():
        items = []
        for spec in episodes:
            state, action = read_episode(data, spec)
            gripper = action[:, 6]
            assert ((gripper == 0.) | (gripper == 1.)).all(), spec['episode_index']
            onsets, valid, distance = label(gripper < .5)
            negative_frames = np.flatnonzero(valid & (distance > HORIZON))
            positive_frames = sorted({int(event-delay) for event in onsets for delay in OFFSETS
                                      if event>=delay and valid[event-delay] and distance[event-delay]==delay})
            items.append(dict(episode=spec['episode_index'], state=pose(state), onsets=onsets.tolist(),
                              positives=positive_frames, negatives=negative_frames, time=distance))
        scale = np.maximum(np.concatenate([i['state'] for i in items], axis=0).std(axis=0), .02) if scales is None else scales[task]
        fitted[task] = scale
        for item in items:
            item['state'] /= scale
        records[task] = items
        report[task] = dict(episodes=len(items), episodes_with_sustained_onset=sum(bool(i['onsets']) for i in items),
                            positive_episodes=sum(bool(i['positives']) for i in items), total_onsets=sum(len(i['onsets']) for i in items),
                            open_near_windows=sum(len(i['positives']) for i in items),
                            open_far_windows=sum(len(i['negatives']) for i in items))
    return records, fitted, report


def pair(split, records):
    pairs, missing = [], []
    for task, episodes in records.items():
        by_episode = {i['episode']: i for i in episodes}
        for ep in episodes:
            candidates = [it for it in episodes if it['episode']!=ep['episode'] and len(it['negatives'])]
            for frame in ep['positives']:
                distances = []
                for candidate in candidates:
                    delta = candidate['state'][candidate['negatives']] - ep['state'][frame]
                    values = np.mean(delta**2, axis=-1)
                    best = int(values.argmin())
                    distances.append((float(np.sqrt(values[best])), candidate['episode'], int(candidate['negatives'][best])))
                if not distances:
                    missing.append((task, ep['episode'], frame))
                    continue
                score, other, negative_frame = min(distances)
                positive = dict(split=split, task_index=task, episode_index=ep['episode'], frame=frame,
                                next_sustained_close=int(ep['time'][frame]))
                negative = dict(split=split, task_index=task, episode_index=other, frame=negative_frame,
                                next_sustained_close_within_horizon=False)
                assert by_episode[other]['time'][negative_frame] > HORIZON
                pairs.append(dict(positive=positive, negative=negative, pose_RMS=score))
    support = set((i['positive']['episode_index'], i['positive']['frame']) for i in pairs)
    assert len(support) == len(pairs)
    return pairs, missing


def self_test():
    # A one-step closing spike and a closure with only three preceding open samples are not labels.
    a = np.array([False]*5+[True]+[False]*3+[True]*5+[False]*10+[True]*8+[False]*50)
    onsets, valid, distance = label(a)
    assert onsets.tolist()==[24] and valid[20] and distance[20]==4
    assert not valid[25] and not valid[-1]
    return {'isolated_spike_and_partial_open_rejected': True,
            'requires_open_history_and_full_future_label_support': True}


def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    target = BASE/'targets.json'
    assert not target.exists()
    test = self_test()
    train, val = Windows('train'), Windows('validation')
    train_ids, val_ids = ({x['episode_index'] for x in data.episodes} for data in (train,val))
    assert len(train_ids)==308 and len(val_ids)==71 and not train_ids & val_ids
    tr, scale, tr_stats = pack(train)
    vd, _, val_stats = pack(val, scale)
    tp, miss_train = pair('train',tr)
    vp, miss_val = pair('validation',vd)
    for support, rows in ((train_ids,tp), (val_ids,vp)):
        assert all(row[key]['episode_index'] in support for row in rows for key in ('positive','negative'))
    rows = dict(utc=now(), job=os.environ.get('SLURM_JOB_ID'), cpu_step=os.environ.get('SLURM_STEP_ID'),
                status='measured_clean_closing_transition_support', train_statistics=tr_stats, validation_statistics=val_stats,
                label='binary demonstrator gripper open-to-sustained-close command; no contact or closure force annotation',
                future_label_offsets=OFFSETS, prediction_horizon=HORIZON, poses_use_current_proprio_only=True, tests=test,
                read_Plus_data=False, read_images_or_pretrained_features=False, source_sha256=sha(__file__),
                split_sha256=sha(ROOT/'dataset_split_v3.json'), train=tp, validation=vp, train_missing=miss_train, validation_missing=miss_val)
    rows['identity_sha256']=digest(rows)
    write(target, rows)
    for name, p in [('train',tp),('validation',vp)]:
        gaps=[row['pose_RMS'] for row in p]
        print(name,len(p),dict(episodes=len({r['positive']['episode_index'] for r in p}), median_pose_RMS=median(gaps),
                              time_offsets=Counter(r['positive']['next_sustained_close'] for r in p)),flush=True)


if __name__=='__main__':
    run()
