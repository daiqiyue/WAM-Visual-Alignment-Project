"""Test a locked image operator on the retained paired development starts."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import os
from pathlib import Path

import numpy as np

from . import periodic


BASE = periodic.BASE
ANCHOR = BASE.parent / 'v184_query_free_wrist_policy/development'
SCREEN = BASE / 'start_screen.json'
PLAN = BASE / 'measurement_plan.json'
read, write, sha = periodic.read, periodic.write_new, periodic.sha


def array_hash(value):
    return hashlib.sha256(value.tobytes()).hexdigest()


def cohort():
    rows = [r for i in range(7) for r in read(ANCHOR / f'verified_shard{i}.json')['rows']]
    assert len(rows) == len({r['case_id'] for r in rows}) == 140
    return rows


def archive(row):
    path = Path(row['metadata']).parent
    guard = read(path / 'canonical_start_guard.json')
    assert guard['passed'] and row['policy_seed'] == 7
    with np.load(path / 'first_current_before_guard.npz', allow_pickle=False) as data:
        observation = {k: data[k].copy() for k in (*periodic.CAMERAS, 'proprio')}
        observation['instruction'] = str(data['instruction'].item())
    fields = ('image_sha256', 'wrist_sha256', 'proprio_sha256')
    assert all(array_hash(observation[k]) == guard['actual'][field]
               for k, field in zip((*periodic.CAMERAS, 'proprio'), fields, strict=True))
    assert observation['instruction'] == guard['actual']['instruction']
    return observation, guard['actual']


def adjusted(obs, thresholds):
    results = {}
    for cam in periodic.CAMERAS:
        corrected, score = periodic.correct(obs[cam], thresholds[cam])
        if corrected is obs[cam]:
            pixels = 0
        else:
            delta = corrected.astype(np.int16) - obs[cam]
            assert np.abs(delta).max() <= periodic.MAX_EDIT and (delta[..., 0] == delta[..., 1]).all()
            assert (delta[..., 0] == delta[..., 2]).all()
            pixels = int(np.count_nonzero(delta[..., 0]))
        results[cam] = dict(image=corrected, score=score, changed_pixels=pixels)
    return results


def rmse(left, right):
    return float(np.sqrt(np.mean((left.astype(np.float32) - right) ** 2, dtype=np.float64)))


def freeze():
    periodic.fixture()
    assert not PLAN.exists()
    fit = read(periodic.FIT)
    assert fit['source_sha256'] == sha(periodic.__file__) and fit['split_sha256'] == sha(periodic.SPLIT)
    assert fit['plus_inputs'] == fit['optimizer_updates'] == 0
    rows = cohort()
    files = (Path(__file__), Path(periodic.__file__), periodic.FIT, periodic.SPLIT,
             *(ANCHOR / f'verified_shard{i}.json' for i in range(7)))
    assert len({r['protocol_sha256'] for r in rows}) == len({r['checkpoint_sha256'] for r in rows}) == 1
    plan = dict(cases=[r['case_id'] for r in rows], protocol=rows[0]['protocol_sha256'],
                checkpoint=rows[0]['checkpoint_sha256'], max_intensity=periodic.MAX_EDIT,
                compare='same physical start, native and filtered, fixed seeds, first four xyz and rotation',
                measurement_only=True, policy_updates=0, scored_rollouts=0, sources={str(f): sha(f) for f in files})
    write(PLAN, plan)


def checked():
    plan, fit = read(PLAN), read(periodic.FIT)
    assert all(sha(path) == digest for path, digest in plan['sources'].items())
    return plan, fit


def pixels():
    plan, fit = checked()
    rows = cohort()
    assert [r['case_id'] for r in rows] == plan['cases']
    clean = {(r['task_index'], r['init_state_id']): archive(r) for r in rows if r['suite'] == 'clean'}
    measured, counts, task_mapping = [], Counter(), {}
    for row in rows:
        current, guard = archive(row)
        reference, clean_guard = clean[row['task_index'], row['init_state_id']]
        for key in ('post_warmup_simulator_state_sha256', 'proprio_sha256', 'instruction'):
            assert guard[key] == clean_guard[key]
        calibration_task = fit['tasks'][periodic.label(current['instruction'])]
        assert task_mapping.setdefault(row['task_index'], calibration_task) == calibration_task
        result = adjusted(current, fit['thresholds'][str(calibration_task)])
        edits = {}
        for cam, value in result.items():
            after = value.pop('image')
            edits[cam] = dict(**value, raw=rmse(current[cam], reference[cam]), adjusted=rmse(after, reference[cam]))
        changed = any(v['changed_pixels'] for v in edits.values())
        counts[row['category']] += changed
        measured.append(dict(case=row['case_id'], task=row['task_index'], calibration_task=calibration_task, category=row['category'],
                             baseline_success=bool(row['success']), changed=changed, cameras=edits))
    assert len(measured) == len(rows) == 140
    assert set(task_mapping) == set(task_mapping.values()) == set(range(10))
    write(SCREEN, dict(plan=sha(PLAN), thresholds_from_original_clean=True, rows=measured, edited_cases=counts,
                       task_index_to_calibration_task=task_mapping))
    print('ARCHIVED_START_PERIODIC_PIXEL_SCREEN', dict(counts), flush=True)


def actions():
    import torch
    from wrappers.models import CurrentObservation
    from v33.common import allocation
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint
    from v415_visual_recovery_bound import probe as replay

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan, fit = checked()
    source = read(SCREEN)
    assert source['plan'] == sha(PLAN)
    selected = {r['case']: r for r in source['rows'] if r['changed']}
    if not selected:
        print('NO_EDITED_STARTS', flush=True)
        return
    # Keep all detected cases. The clean observation only serves as an evaluation target.
    rows = cohort()
    clean = {(r['task_index'], r['init_state_id']): r for r in rows if r['suite'] == 'clean'}
    spec = gallery.checked()
    point = spec['source_checkpoint']
    assert point['receipt']['sha256'] == plan['checkpoint']
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    agent = native.restored(out, plan, point, spec)
    fingerprint = FrozenCheckpointFingerprint()
    assert fingerprint(agent.model) == point['fingerprint']
    agent.model.eval().requires_grad_(False)
    result = []
    for row in (r for r in rows if r['case_id'] in selected):
        obs, guard = archive(row)
        target_row = clean[row['task_index'], row['init_state_id']]
        _, target_guard = archive(target_row)
        assert guard['post_warmup_simulator_state_sha256'] == target_guard['post_warmup_simulator_state_sha256']
        src = selected[row['case_id']]
        calibration_task = fit['tasks'][periodic.label(obs['instruction'])]
        assert calibration_task == src['calibration_task']
        edits = adjusted(obs, fit['thresholds'][str(calibration_task)])
        assert {k:v['changed_pixels'] for k,v in edits.items()} == {k:v['changed_pixels'] for k,v in src['cameras'].items()}
        raw = CurrentObservation(**obs)
        filtered = CurrentObservation(edits['image']['image'], edits['wrist_image']['image'], raw.proprio, raw.instruction)
        with torch.no_grad():
            original = replay.predict(agent, raw, row['policy_seed'])
            candidate = replay.predict(agent, filtered, row['policy_seed'])
        expected = []
        for r in (row, target_row):
            path = Path(r['metadata']).with_name('actions.npy')
            assert sha(path) == r['executed_action_array_sha256']
            expected.append(np.load(path, allow_pickle=False)[:8])
        np.testing.assert_array_equal(original, expected[0])
        result.append(dict(case=row['case_id'], category=row['category'], task=row['task_index'],
                           reference=expected[1].tolist(), native=original.tolist(), edited=candidate.tolist()))
        print('PERIODIC_START_ACTION_EXACT', row['case_id'], flush=True)
    assert len(result) == len(selected) and fingerprint(agent.model) == point['fingerprint']
    write(out / 'completed.json', dict(plan=sha(PLAN), screen_sha256=sha(SCREEN), rows=result, optimizer_updates=0))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('operation', choices=('freeze', 'pixels', 'actions'))
    operation = cli.parse_args().operation
    if operation == 'freeze':
        freeze()
        pixels()
    else:
        {'pixels': pixels, 'actions': actions}[operation]()
