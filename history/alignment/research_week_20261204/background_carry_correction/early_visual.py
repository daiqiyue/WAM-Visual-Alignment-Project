"""Fit a two-view location residual for a carried object at fixed early leads."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import os
from pathlib import Path
from statistics import mean
from time import sleep

import numpy as np
from requests.exceptions import ConnectionError, Timeout
from scipy.spatial.transform import Rotation
from urllib3.exceptions import ProtocolError

from research_week_20261204.camera_geometry_gate.qualify import ALIGN, read, sha, write
from research_week_20261204.local_grasp_likelihood.geometry import project, sample_grid
from research_week_20261204.relative_placement_alignment import fit
from v150_clean_demo_physics.range_h5 import RangeFile
from .clean_readout import role, state
from .validation_labels import PLAN as VALIDATION_PLAN


HERE = Path(__file__).resolve().parent
PLAN = HERE / 'early_visual_execution_v2.json'
TRAIN = HERE / 'clean_labels_CPU_7594501/verified.json'
VALIDATION = HERE / 'validation_CPU_7594693/verified.json'
LEADS = (48, 64, 32)
ARMS = ('role_median', 'proprio', 'visual', 'shuffled')
PENALTY = 0.1
OFFSETS = np.r_[np.zeros((1, 3)), np.eye(3) * .015, -np.eye(3) * .015]


class RetryRangeFile(RangeFile):
    def block(self, index):
        for delay in (1, 3, 8, None):
            try:
                return super().block(index)
            except (ConnectionError, Timeout, ProtocolError) as error:
                if delay is None:
                    raise
                print('Retry clean HDF5 byte block', index, type(error).__name__, flush=True)
                sleep(delay)


def freeze():
    assert not PLAN.exists()
    paths = (Path(__file__), HERE / 'EARLY_VISUAL.sbatch', HERE / 'early_visual_protocol.md',
             TRAIN, VALIDATION_PLAN, fit.SPLIT, fit.CALIBRATION, fit.RAW_PLAN,
             fit.ENCODER / 'config.json', fit.ENCODER / 'model.safetensors', Path(fit.__file__),
             HERE / 'clean_readout.py', HERE.parent / 'local_grasp_likelihood/geometry.py',
             HERE.parent / 'grasp_offset_transfer/visual_fit.py',
             ALIGN / 'v315_raw_camera_probe_recovery/extract.py',
             ALIGN / 'v150_clean_demo_physics/range_h5.py',
             HERE / 'early_visual_failed_7594815/early_visual_execution.json')
    write(PLAN, dict(sources={str(p): sha(p) for p in paths}, validation=str(VALIDATION), leads=list(LEADS),
                     arms=list(ARMS), ridge=PENALTY, plus_training_inputs=0, primary_lead=48))
    print('Frozen two-view readout', sha(PLAN), flush=True)


def labels(proof_path, index, is_training):
    proof = read(proof_path)
    filemap = proof['files'] if is_training else proof['assets']
    partition = 'train' if is_training else 'validation'
    rows = []
    for path, digest in filemap.items():
        path = Path(path)
        assert sha(path) == digest
        for r in read(path)['rows']:
            assert index[r['episode']] == (r['task'], partition)
            if r['lead'] in LEADS and r.get('status', 'valid') == 'valid':
                rows.append(r)
    return sorted(rows, key=lambda r: (r['task'], r['episode'], r['frame'], role(r)))


def nominal_by_role(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['lead'], role(r)].append(r)
    return {key: np.median([r['hand_relative'] for r in group], axis=0) for key, group in groups.items()
            if len({r['episode'] for r in group}) >= 5}


def visual_features(grid, pose, nominal, calibration):
    rotation = Rotation.from_rotvec(pose[3:6])
    points = pose[:3] + rotation.apply(nominal + OFFSETS)
    channels = []
    for i, view in enumerate(('external', 'wrist')):
        uv, visible = project(points, pose, calibration, view)
        channels.extend((sample_grid(grid[i], uv, visible).ravel(), visible.astype(float)))
    return np.concatenate(channels)


def cached_features(path, samples):
    proof = read(path)
    assert proof['lock'] == sha(PLAN) and proof['validation'] == sha(VALIDATION)
    key_fields = ('episode', 'task', 'lead', 'frame', 'goal')
    assert [{k:r[k] for k in key_fields} for r in proof['features']] == [{k:r[k] for k in key_fields} for r in samples]
    feature_rows = [dict(r, pose=np.asarray(r['pose']), nominal=np.asarray(r['nominal']), visual=np.asarray(r['visual']))
                    for r in proof['features']]
    return feature_rows, proof['hashes'], proof['bytes']


def collect(rows, priors, vision, calibration, fold, cache_dir):
    import h5py
    from research_week_20261204.grasp_offset_transfer.visual_fit import IMAGE_KEYS, sha_frame
    from research_week_20261204.scene_visual.validate import labels as raw_labels
    specs = raw_labels.checked()['tasks']
    grouped = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if (r['lead'], role(r)) in priors:
            grouped[r['task']][r['episode']].append(r)
    features, hashes, traffic = [], {}, {}
    for task, episodes in sorted(grouped.items()):
        product = cache_dir/f'{fold}_{task}.json'
        if product.exists():
            completed, fingerprints, traffic[str(task)] = cached_features(product, [r for group in episodes.values() for r in group])
            features.extend(completed)
            hashes.update(fingerprints)
            print(fold, 'reused task', task, 'cumulative_frames', len(features), flush=True)
            continue
        config = specs[str(task)]
        source = {r['episode']: r for r in config['records']}
        assert 'libero_10' in config['url'].lower() and 'libero-plus' not in config['url'].lower()
        completed, fingerprints = [], {}
        with RetryRangeFile(config['url'], byte_limit=512 * 1024**2) as stream, h5py.File(stream,'r') as archive:
            for episode, samples in sorted(episodes.items()):
                record = source[episode]
                assert record['split'] == fold and all(r['raw_demo'] == record['raw_demo'] for r in samples)
                demo = archive['data'][record['raw_demo']]
                cache = {}
                for r in samples:
                    frame = r['frame']
                    if frame not in cache:
                        pose = np.r_[demo['obs/ee_states'][frame], demo['obs/gripper_states'][frame]]
                        images = [np.ascontiguousarray(demo[f'obs/{name}'][frame][::-1, ::-1]) for name in IMAGE_KEYS]
                        cache[frame] = pose, vision.grid(images)
                        fingerprints[f'{episode}/{frame}'] = sha_frame(np.stack(images), pose)
                    pose, grid = cache[frame]
                    assert raw_labels.qualified(np.asarray(r['pose']), pose, config['limits'])
                    nominal = priors[r['lead'], role(r)]
                    visual = visual_features(grid, pose, nominal, calibration[task])
                    completed.append(dict(r, pose=pose, nominal=nominal, visual=visual))
            traffic[str(task)] = stream.downloaded
        serialized = [dict(r, pose=r['pose'].tolist(), nominal=r['nominal'].tolist(), visual=r['visual'].tolist())
                      for r in completed]
        temp = product.with_name(product.name + f'.{os.environ["SLURM_JOB_ID"]}.tmp')
        write(temp, dict(lock=sha(PLAN), validation=sha(VALIDATION), features=serialized,
                         hashes=fingerprints, bytes=traffic[str(task)]))
        os.replace(temp, product)
        features.extend(completed)
        hashes.update(fingerprints)
        print(fold, 'task', task, 'cumulative_frames', len(features), flush=True)
    assert len(features) <= len(rows) and all(np.isfinite(r['visual']).all() for r in features)
    return features, hashes, traffic


def shuffle_index(rows):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[role(r)].append(i)
    permutation = np.arange(len(rows))
    for indices in groups.values():
        ordered = sorted(indices, key=lambda i: sha256(f"carry-screen/{i}".encode()).digest())
        episodes = np.array([rows[i]['episode'] for i in ordered])
        for shift in range(1, len(ordered)):
            if (episodes != np.roll(episodes, shift)).all():
                permutation[ordered] = np.roll(ordered, shift)
                break
        else:
            ordered = sorted(ordered, key=lambda i: rows[i]['episode'])
            episodes = np.array([rows[i]['episode'] for i in ordered])
            shift = max(np.unique(episodes, return_counts=True)[1])
            assert (episodes != np.roll(episodes, shift)).all()
            permutation[ordered] = np.roll(ordered, shift)
    assert len(set(permutation)) == len(rows)
    return permutation


def design(rows, roles):
    return np.stack([state(r, roles) for r in rows]), np.stack([r['visual'] for r in rows])


def predict(train, validation, roles):
    train_state, train_visual = design(train, roles)
    val_state, val_visual = design(validation, roles)
    nominal = np.stack([r['nominal'] for r in validation])
    target = np.stack([np.asarray(r['hand_relative']) - r['nominal'] for r in train])
    shuffled = shuffle_index(train)
    assert all(train[i]['episode'] != train[j]['episode'] and role(train[i]) == role(train[j])
               for i, j in enumerate(shuffled))
    train_design = dict(proprio=train_state, visual=np.column_stack((train_state, train_visual)),
                        shuffled=np.column_stack((train_state, train_visual[shuffled])))
    validation_design = dict(proprio=val_state, visual=np.column_stack((val_state, val_visual)))
    validation_design['shuffled'] = validation_design['visual']
    model = {arm: fit.fit_ridge(x, target, PENALTY) for arm, x in train_design.items()}
    estimates = {arm: nominal + fit.apply(model[arm], validation_design[arm]) for arm in model}
    observations = []
    for i, r in enumerate(validation):
        residual = {key: value[i] - r['hand_relative'] for key, value in dict(role_median=nominal, **estimates).items()}
        rotation = Rotation.from_rotvec(r['pose'][3:6])
        errors = {arm: dict(cm3d=float(100*np.linalg.norm(delta)),
                            xy_cm=float(100*np.linalg.norm(rotation.apply(delta)[:2])))
                  for arm, delta in residual.items()}
        observations.append(dict(episode=r['episode'], task=r['task'], lead=r['lead'], frame=r['frame'], role=role(r),
                                 label=r['hand_relative'], error_cm=errors))
    return model, observations


def metrics(rows):
    episodes = defaultdict(list)
    for r in rows:
        episodes[r['episode']].append(r)
    per_episode = {e: {arm: {dim: mean(r['error_cm'][arm][dim] for r in group) for dim in ('xy_cm', 'cm3d')}
                       for arm in ARMS} for e, group in episodes.items()}
    return dict(frames=len(rows), episodes=len(episodes), mean={
        arm: {dim: mean(v[arm][dim] for v in per_episode.values()) for dim in ('xy_cm', 'cm3d')} for arm in ARMS},
        visual_vs_proprio_episode_wins=sum(v['visual']['xy_cm'] < v['proprio']['xy_cm'] for v in per_episode.values()),
        visual_vs_proprio_episode_losses=sum(v['visual']['xy_cm'] > v['proprio']['xy_cm'] for v in per_episode.values()))


def run():
    from research_week_20261204.grasp_offset_transfer.visual_fit import Vision, load_calibration, setup

    lock = read(PLAN)
    assert all(sha(Path(path)) == digest for path, digest in lock['sources'].items())
    label_proof = read(VALIDATION)
    assert label_proof['plan'] == sha(VALIDATION_PLAN) and label_proof['plus_inputs'] == 0
    split = {r['episode_index']: (r['task_index'], r['split']) for r in read(fit.SPLIT)['episodes']}
    train, validation = labels(TRAIN, split, True), labels(VALIDATION, split, False)
    assert {r['episode'] for r in train}.isdisjoint(r['episode'] for r in validation)
    alloc = setup()
    out = HERE / f"early_visual_GPU_{alloc['JobId']}"
    out.mkdir()
    cache = HERE/f'early_visual_features_{sha(PLAN)[:16]}'
    cache.mkdir(exist_ok=True)
    priors = nominal_by_role(train)
    calibration, vision = load_calibration(), Vision()
    train, train_hashes, train_traffic = collect(train, priors, vision, calibration, 'train', cache)
    validation, validation_hashes, validation_traffic = collect(validation, priors, vision, calibration, 'validation', cache)
    assert train_hashes.keys().isdisjoint(validation_hashes)
    all_rows, results, all_models = [], {}, {}
    for lead in LEADS:
        training = [r for r in train if r['lead'] == lead]
        selected = [r for r in validation if r['lead'] == lead]
        roles = np.asarray(sorted(key for t, key in priors if t == lead), dtype=str)
        model, records = predict(training, selected, roles)
        by_task = {str(t): metrics([r for r in records if r['task'] == t]) for t in sorted({r['task'] for r in records})}
        results[str(lead)] = dict(metrics(records), by_task=by_task, train_frames=len(training),
                                  train_episodes=len({r['episode'] for r in training}))
        all_models[str(lead)] = dict(roles=roles.tolist(), priors=[priors[lead,k].tolist()
                                                                for k in sorted(k for t,k in priors if t == lead)], heads={arm: {
            k: v.tolist() if isinstance(v, np.ndarray) else v for k,v in m.items()} for arm,m in model.items()})
        all_rows.extend(records)
    peak = results['48']
    average = peak['mean']
    task_wins = sum(r['mean']['visual']['xy_cm'] < r['mean']['proprio']['xy_cm'] for r in peak['by_task'].values())
    admission = (average['visual']['xy_cm'] < min(average[a]['xy_cm'] for a in ('proprio','shuffled'))
                 and task_wins * 2 >= len(peak['by_task']))
    write(out/'heads.json', dict(plan=sha(PLAN), heads=all_models))
    write(out/'frames.json', dict(train=train_hashes, validation=validation_hashes))
    write(out/'verified.json', dict(plan=sha(PLAN), validation_labels=sha(VALIDATION),
                                    heads=sha(out/'heads.json'), frames=sha(out/'frames.json'),
                                    data_byte_counts=dict(train=train_traffic, validation=validation_traffic),
                                    by_lead=results, controls_qualification_supported=admission,
                                    task_wins_primary=task_wins, rows=all_rows, plus_training_inputs=0,
                                    new_policy_rollouts=0))
    print('Primary vision qualification', admission, task_wins, average, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('freeze','run'))
    {'freeze': freeze, 'run': run}[cli.parse_args().mode]()
