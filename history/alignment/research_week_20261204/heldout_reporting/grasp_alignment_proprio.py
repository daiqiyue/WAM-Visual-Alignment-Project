"""Measure the frozen no-image arm independently while visual features are queued."""

from collections import defaultdict
from pathlib import Path
import os

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from . import grasp_alignment_coverage as coverage
from . import grasp_alignment_readout as readout
from ..background_carry_correction.early_visual import OFFSETS, RetryRangeFile
from ..camera_geometry_gate.qualify import CALIBRATION, SPLIT, read, sha, write
from ..local_grasp_likelihood.geometry import project


def design(task, samples, training):
    task_id = str(task)
    spec = read(readout.RAW)['tasks'][task_id]
    records = {row['episode']: row for row in spec['records']}
    names = {row['task_index']: row['instruction'] for row in read(SPLIT)['episodes']}
    geometry = read(CALIBRATION)['camera_calibration'][names[task]]['geometry']
    bank = coverage.BANK / f'task_{task}/library.npz'
    assert sha(bank) == training['sources'][str(bank)]
    groups = defaultdict(list)
    for row in samples:
        groups[row['episode']].append(row)
    features = []
    with np.load(bank, allow_pickle=False) as registered, RetryRangeFile(spec['url'], byte_limit=128 * 1024**2) as stream, \
            h5py.File(stream, 'r') as archive:
        for episode, group in groups.items():
            record = records[episode]
            assert all((row['raw_demo'], row['split']) == (record['raw_demo'], record['split']) for row in group)
            if record['split'] == 'train':
                actions, poses = registered[f'e{episode}_cmd'], registered[f'e{episode}_pose']
            else:
                demo = archive['data'][record['raw_demo']]
                raw = demo['actions'][:]
                saved = readout.ROOT / record['source_input']
                assert sha(saved) == record['source_input_sha256']
                with np.load(saved, allow_pickle=False) as proof:
                    np.testing.assert_array_equal(raw[proof['raw_frames']], proof['expert_actions'])
                actions = raw[1:]
                poses = np.c_[demo['obs/ee_states'][:], demo['obs/gripper_states'][:]][:len(actions)]
            for row in group:
                frame = row['frame']
                pose = poses[frame]
                assert (actions[frame - 3:frame, 6] > 0).all()
                assert np.isclose(1000 * abs(pose[6] - pose[7]), row['opening_mm'])
                points = pose[:3] + Rotation.from_rotvec(pose[3:6]).apply(OFFSETS)
                visible = [project(points, pose, geometry, view)[1] for view in ('external', 'wrist')]
                features.append(np.concatenate((readout.causal_features(poses, actions, frame), *visible)))
    print('Registered causal nonvisual features', task, len(features), stream.downloaded, flush=True)
    return features


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    readout.checked(readout.EXECUTION)
    samples = readout.rows()
    training = read(readout.TRAIN)
    is_train = np.array([row['split'] == 'train' for row in samples])
    train = np.array(samples, dtype=object)[is_train]
    val = np.array(samples, dtype=object)[~is_train]
    roles = sorted({readout.role(row) for row in train})
    features = []
    for task in range(10):
        features.extend(design(task, [row for row in samples if row['task'] == task], training))
    assert len(features) == len(samples)
    x = np.c_[[[readout.role(r) == role for role in roles] for r in samples], features]
    y = np.array([row['class_name'] == 'held' for row in samples], dtype=int)
    model = readout.fit(x[is_train], y[is_train], readout.weights(train, y[is_train]))
    p = readout.predict(model, x[~is_train])
    metrics = readout.measure(val, y[~is_train], p)
    out = readout.HERE / f'grasp_alignment_proprio_CPU_{os.environ["SLURM_JOB_ID"]}'
    out.mkdir()
    write(out / 'verified.json', dict(lock=sha(readout.EXECUTION), fit_code=sha(Path(__file__)),
                                      model=model, roles=roles, metrics=metrics,
                                      train_rows=len(train), validation_rows=len(val), plus_training_inputs=0,
                                      new_policy_updates=0, rgb_inputs=0,
                                      predictions=[dict(row, held_probability=float(prob))
                                                   for row, prob in zip(val, p, strict=True)]))
    print('Independent clean no-image reference', metrics, flush=True)


if __name__ == '__main__':
    run()
