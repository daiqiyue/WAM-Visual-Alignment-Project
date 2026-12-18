"""Measure clean visual label coverage for carried motion in any direction."""

import json
import os
from pathlib import Path

import cv2
import numpy as np

from v6.data import Windows
from v33.common import ROOT, digest, now, sha, write
from v128_clean_motion_prior.retrieval import read_episode
from v157_clean_carried_regions import mine as carried
from v157_clean_carried_regions.expand_events import coverage


BASE = Path(__file__).resolve().parent
MIN_TRAVEL = .025
ENDPOINTS = (slice(4, 7), slice(14, 17))


def displacement(observations, close):
    early, late = [np.median(observations[close + span.start:close + span.stop, :3], axis=0) for span in ENDPOINTS]
    return late - early


def tests():
    fake = np.zeros((22, 8))
    fake[14:, :3] = [.026, -.008, 0]
    assert np.linalg.norm(displacement(fake, 0)) > MIN_TRAVEL and displacement(fake, 0)[2] == 0
    fake[14, :3] = [1., 0., 0.]
    assert np.allclose(displacement(fake, 0), [.026, -.008, 0])
    fake[14:, :3] = [0., 0., 0.]
    assert np.array_equal(displacement(fake, 0), np.zeros(3))
    return dict(horizontal_motion_admitted=True, single_pose_spike_ignored=True)


def run():
    assert os.environ['MUJOCO_GL'] == 'disable' and not os.environ.get('CUDA_VISIBLE_DEVICES')
    cv2.setNumThreads(1)
    verified = carried.BASE / 'expanded_verified.json'
    accepted = json.loads(verified.read_text())
    preexisting = carried.BASE / f"EXPAND_{accepted['cpu_job']}" / 'completed.json'
    assert sha(preexisting) == accepted['completed_sha256']
    old, events, geometry = [json.loads(path.read_text()) for path in (preexisting, carried.LABEL, carried.GEOMETRY)]
    assert old['only_original_clean'] and events['clean_only'] and not events['Plus_data_read'] and not geometry['used_Plus']
    aperture_min = events['thresholds']['train_aperture_q05'] + events['thresholds']['margin']
    selected = {}
    for split in ('train', 'validation'):
        ds = Windows(split)
        specs = {x['episode_index']: x for x in ds.episodes}
        selected[split] = []
        states = {}
        old_ids = {(r['episode'], r['anchor']) for r in old['results'][split]['rows']}
        for r in events['per_event'][split]:
            ep, close = r['episode'], r['close_step']
            assert r['split'] == split and (r['episode'], r['anchor']) == (ep, close - 8)
            if (ep, r['anchor']) in old_ids:
                assert r['large_lift_and_retained_aperture']
                continue
            if ep not in states:
                states[ep], _ = read_episode(ds, specs[ep])
            motion = displacement(states[ep], close)
            if np.linalg.norm(motion) >= MIN_TRAVEL:
                group = 'prior_aperture_pass' if r['settled_aperture'] >= aperture_min else 'prior_aperture_fail'
                selected[split].append(dict(r, cohort=group, carry_displacement_metres=motion.tolist()))
    assert not {x['episode'] for x in selected['train']} & {x['episode'] for x in selected['validation']}
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'CPU_{job}'
    out.mkdir()
    inputs = (Path(__file__), Path(carried.__file__), preexisting, verified, carried.LABEL, carried.GEOMETRY, ROOT / 'dataset_split_v3.json')
    plan = dict(utc=now(), original_clean_only=True, minimum_displacement=MIN_TRAVEL, median_offsets=[[4, 5, 6], [14, 15, 16]],
                tests=tests(), schedule=selected, sources={str(p): sha(p) for p in inputs})
    plan['identity_sha256'] = digest(plan)
    write(out / 'plan.json', plan)
    result = {}
    env, _ = carried.model_fixture()
    try:
        sim = env.sim
        joints = carried.set_hand(sim)
        rotation = sim.data.body_xmat[sim.model.body_name2id('robot0_right_hand')].reshape(3, 3).copy()
        tip = sim.data.site_xpos[sim.model.site_name2id('gripper0_grip_site')].copy()
        for split, scheduled in selected.items():
            ds = Windows(split)
            specs = {x['episode_index']: x for x in ds.episodes}
            rows = []
            for r in scheduled:
                spec = specs[r['episode']]
                camera = geometry['camera_calibration'][spec['instruction']]['geometry']['external']
                track = carried.inspect(ds, spec, r, camera, (sim, joints, tip, rotation))
                rows.append(dict(track, cohort=r['cohort'], carry_displacement_metres=r['carry_displacement_metres']))
            original = old['results'][split]['rows']
            assert len({(r['episode'], r['anchor']) for r in rows + original}) == len(rows) + len(original)
            stats = {group: coverage([r for r in rows if r['cohort'] == group]) for group in ('prior_aperture_pass', 'prior_aperture_fail')}
            stats['combined'] = coverage(original + rows)
            result[split] = dict(stats=stats, added_rows=rows)
            print(split, stats, flush=True)
    finally:
        env.close()
    write(out / 'completed.json', dict(utc=now(), job=job, plan=plan['identity_sha256'], stats=result, original_clean_only=True,
          prior_records_preserved=True, video_and_motion_thresholds_unchanged=True, policy_updates=0, new_rollouts=0))


if __name__ == '__main__':
    run()
