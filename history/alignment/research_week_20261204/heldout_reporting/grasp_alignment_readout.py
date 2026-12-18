"""Fit and compare causal clean-only readouts for target-specific bilateral contact."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
import os

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import expit

from . import grasp_alignment_coverage as coverage
from ..camera_geometry_gate.qualify import read, sha, write


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ALIGN = ROOT / 'alignment'
BASE = HERE / 'grasp_alignment_readout_lock.json'
EXECUTION = HERE / 'grasp_alignment_readout_execution.json'
TRAIN = HERE / 'grasp_alignment_coverage_CPU_7599373/verified.json'
VALIDATION = HERE / 'grasp_alignment_validation_CPU_7599474/verified.json'
RAW = coverage.LABELS / 'plan.json'
VISUAL = HERE.parent / 'background_carry_correction/early_visual_execution_v2.json'
ARMS = ('proprio_action_history', 'current_dual_view_dinov2', 'training_image_permutation')
HISTORY = 8
PENALTY = 0.1
SEED = 61204


def checked(path):
    contract = read(path)
    for name, expected in contract['sources'].items():
        assert sha(Path(name)) == expected, name
    return contract


def rows():
    train, val = read(TRAIN), read(VALIDATION)
    assert val['train_coverage'] == sha(TRAIN)
    source = read(RAW)
    assert source['original_clean_only'] and source['holdout_not_opened'] and source['physical_offset'] == 1
    episode_splits = {}
    for task, spec in source['tasks'].items():
        url = spec['url'].lower()
        assert 'libero_10' in url and 'libero-plus' not in url
        for row in spec['records']:
            assert row['episode'] not in episode_splits
            episode_splits[row['episode']] = (int(task), row['split'], row['raw_demo'])
    result = []
    for split, records in (('train', train['training_records']), ('validation', val['validation_records'])):
        ids = {row['episode'] for row in records}
        assert len(ids) == len(records) == {'train': 308, 'validation': 71}[split]
        assert ids == {e for e, (_, fold, _) in episode_splits.items() if fold == split}
        for row in records:
            identity = (row['task'], row['episode'], row['raw_demo'], split)
            assert episode_splits[row['episode']] == (row['task'], split, row['raw_demo'])
            result.extend(dict(zip(('task', 'episode', 'raw_demo', 'split'), identity), **frame)
                          for frame in row['frames'])
    assert Counter(r['split'] for r in result) == {'train': 700, 'validation': 153}
    assert len({(r['episode'], r['frame'], r['target']) for r in result}) == len(result)
    return sorted(result, key=lambda r: (r['task'], r['episode'], r['frame'], r['target']))


def freeze():
    base = checked(BASE)
    assert base['comparison'] == list(ARMS) and base['plus_training_inputs'] == 0
    visual = read(VISUAL)
    shared_visual = {p: h for p, h in visual['sources'].items() if
                     Path(p).name in {'model.safetensors', 'config.json', 'geometry.py',
                                      'visual_fit.py', 'extract.py', 'range_h5.py'} or
                     'v142_projected_grasp' in p}
    for name, expected in shared_visual.items():
        assert sha(Path(name)) == expected, name
    paths = (BASE, Path(__file__), HERE / 'GRASP_ALIGNMENT_READOUT_GPU.sbatch',
             HERE / 'GRASP_ALIGNMENT_READOUT_CPU.sbatch',
             HERE.parent / 'background_carry_correction/early_visual.py',
             ROOT / 'dataset_split_v3.json')
    sources = {str(p): sha(p) for p in paths}
    sources.update(base['sources'])
    sources.update(shared_visual)
    result = rows()
    donor_order(np.array([r for r in result if r['split'] == 'train'], dtype=object))
    write(EXECUTION, dict(sources=sources, arms=list(ARMS), history=HISTORY, penalty=PENALTY, seed=SEED,
                          location='Gripper origin and the existing seven-point 15 mm stencil',
                          image='Current raw RGB only, external then wrist, frozen DINOv2',
                          priors='Uniform role coding and class/episode-balanced logistic objective',
                          score_threshold=0.5, frame_split=dict(Counter(r['split'] for r in result)),
                          plus_training_inputs=0, policy_updates=0))
    print('Frozen visual acquisition readout', sha(EXECUTION), flush=True)


def causal_features(poses, actions, frame):
    assert 0 < frame < len(poses) and len(poses) == len(actions)
    previous = np.arange(frame - HISTORY, frame)
    indices = np.maximum(previous, 0)
    past = np.concatenate((poses[indices], actions[indices]), axis=1)
    past[previous < 0] = 0
    return np.r_[poses[frame], past.ravel(), previous >= 0]


def feature_root():
    folder = HERE / f'grasp_alignment_readout_features_{sha(EXECUTION)[:16]}'
    folder.mkdir(exist_ok=True)
    return folder


def cache_result(folder, task, task_rows):
    table, receipt = folder / f'task_{task}.npz', folder / f'task_{task}.json'
    proof = read(receipt)
    assert proof['inputs'] == sha(EXECUTION) and proof['rows'] == task_rows
    assert proof['feature_sha256'] == sha(table)
    return table, proof


def collect():
    from .grasp_alignment_coverage import BANK
    from ..background_carry_correction.early_visual import RetryRangeFile, visual_features
    from ..grasp_offset_transfer.visual_fit import IMAGE_KEYS, Vision, load_calibration, setup, sha_frame
    import h5py

    checked(EXECUTION)
    allocation = setup()
    vision, calibration = Vision(), load_calibration()
    folder, source, selected = feature_root(), read(RAW), rows()
    for task in range(10):
        task_rows = [r for r in selected if r['task'] == task]
        receipt = folder / f'task_{task}.json'
        if receipt.exists():
            cache_result(folder, task, task_rows)
            print('Reused verified clean task', task, flush=True)
            continue
        start = perf_counter()
        prop, rgb_descriptors, fingerprints = [], [], {}
        spec = source['tasks'][str(task)]
        records = {r['episode']: r for r in spec['records']}
        episodes = defaultdict(list)
        for row in task_rows:
            episodes[row['episode']].append(row)
        bank = BANK / f'task_{task}/library.npz'
        assert sha(bank) == read(TRAIN)['sources'][str(bank)]
        with np.load(bank, allow_pickle=False) as registered, RetryRangeFile(spec['url'], byte_limit=512 * 1024**2) as stream, \
                h5py.File(stream, 'r') as archive:
            for episode, samples in episodes.items():
                record = records[episode]
                demo = archive['data'][record['raw_demo']]
                if record['split'] == 'train':
                    actions, poses = registered[f'e{episode}_cmd'], registered[f'e{episode}_pose']
                else:
                    raw = demo['actions'][:]
                    saved = ROOT / record['source_input']
                    assert sha(saved) == record['source_input_sha256']
                    with np.load(saved, allow_pickle=False) as proof:
                        np.testing.assert_array_equal(raw[proof['raw_frames']], proof['expert_actions'])
                    actions = raw[1:]
                    poses = np.c_[demo['obs/ee_states'][:], demo['obs/gripper_states'][:]][:len(actions)]
                local = {}
                for row in samples:
                    assert row['split'] == record['split'] and record['raw_demo'] == row['raw_demo']
                    frame = row['frame']
                    assert (actions[frame - 3:frame, 6] > 0).all()
                    assert np.isclose(1000 * abs(poses[frame, 6] - poses[frame, 7]), row['opening_mm'])
                    if frame not in local:
                        rgb = [np.ascontiguousarray(demo[f'obs/{key}'][frame][::-1, ::-1]) for key in IMAGE_KEYS]
                        grid = vision.grid(rgb)
                        visual = visual_features(grid, poses[frame], np.zeros(3), calibration[task])
                        assert visual.shape == (2 * (7 * 32 + 7),)
                        # Visibility comes from causal pose and calibration. Give it to all three arms.
                        appearance = np.r_[visual[:224], visual[231:455]]
                        geometry = np.r_[visual[224:231], visual[455:462]]
                        local[frame] = (np.r_[causal_features(poses, actions, frame), geometry], appearance)
                        fingerprints[f'{episode}/{frame}'] = sha_frame(np.stack(rgb), poses[frame])
                    causal, visual = local[frame]
                    prop.append(causal)
                    rgb_descriptors.append(visual)
            bytes_read = stream.downloaded
        proprio, descriptors = np.stack(prop), np.stack(rgb_descriptors)
        assert len(proprio) == len(descriptors) == len(task_rows)
        assert np.isfinite(proprio).all() and np.isfinite(descriptors).all()
        path = receipt.with_suffix('.npz')
        temp = path.with_name(f'{path.name}.{allocation["JobId"]}.tmp')
        with temp.open('xb') as handle:
            np.savez_compressed(handle, proprio=proprio, visual=descriptors)
        os.replace(temp, path)
        write(receipt, dict(inputs=sha(EXECUTION), feature_sha256=sha(path), rows=task_rows, rgb=fingerprints,
                            ranges_bytes=bytes_read, allocation=allocation['JobId'], seconds=perf_counter()-start))
        print('Registered current clean RGB', task, len(task_rows), bytes_read, flush=True)


def role(row):
    return row['task'], row['target']


def donor_order(training):
    groups = defaultdict(list)
    for idx, row in enumerate(training):
        groups[role(row)].append(idx)
    lookup = np.arange(len(training))
    generator = np.random.default_rng(SEED)
    for indexes in groups.values():
        episodes = np.array([training[idx]['episode'] for idx in indexes])
        same = episodes[:, None] == episodes
        costs = generator.random(same.shape)
        costs[same] = np.inf
        targets, donors = linear_sum_assignment(costs)
        assert np.isfinite(costs[targets, donors]).all()
        lookup[np.array(indexes)[targets]] = np.array(indexes)[donors]
    assert np.array_equal(np.sort(lookup), np.arange(len(training)))
    return lookup


def weights(observations, target):
    by_class = [Counter(r['episode'] for r, y in zip(observations, target, strict=True) if y == c) for c in (0, 1)]
    return np.array([0.5 / (len(by_class[y]) * by_class[y][r['episode']])
                     for r, y in zip(observations, target, strict=True)])


def fit(x, target, weight):
    center = weight @ x
    scale = np.sqrt(weight @ np.square(x - center))
    scale[scale < 1e-6] = 1.0
    design = np.c_[(x - center) / scale, np.ones(len(x))]

    def objective(p):
        scores = design @ p
        nll = weight @ (np.logaddexp(0, scores) - target * scores)
        residual = weight * (expit(scores) - target)
        regularized = np.r_[p[:-1], 0.]
        return nll + PENALTY/2 * (regularized @ regularized), design.T @ residual + PENALTY * regularized

    result = minimize(objective, np.zeros(design.shape[1]), jac=True, method='L-BFGS-B',
                      options=dict(ftol=1e-13, gtol=1e-8, maxiter=700))
    assert result.success and np.max(np.abs(result.jac)) < 2e-5, result.message
    return dict(center=center.tolist(), scale=scale.tolist(), coefficient=result.x[:-1].tolist(),
                intercept=float(result.x[-1]), iterations=int(result.nit))


def predict(model, x):
    return expit(((x - model['center']) / model['scale']) @ model['coefficient'] + model['intercept'])


def measure(observations, target, probabilities):
    scores = probabilities >= 0.5
    accuracy = scores == target
    results = {'frames': len(accuracy), 'episodes': len({r['episode'] for r in observations})}
    for y, name in ((0, 'unheld'), (1, 'held')):
        indexes = target == y
        results[name] = dict(correct=int(accuracy[indexes].sum()), total=int(indexes.sum()))
    if len(set(target)) == 2:
        weight = weights(observations, target)
        results['episode_balanced_accuracy'] = float(weight @ accuracy)
        p = np.clip(probabilities, 1e-12, 1 - 1e-12)
        results['episode_balanced_log_loss'] = float(weight @ (-target*np.log(p)-(1-target)*np.log1p(-p)))
    return results


def score():
    checked(EXECUTION)
    selected = rows()
    folder = feature_root()
    prop, visual, proofs = [], [], {}
    for task in range(10):
        task_rows = [r for r in selected if r['task'] == task]
        source, proof = cache_result(folder, task, task_rows)
        proofs[str(source)] = proof['feature_sha256']
        proofs[str(source.with_suffix('.json'))] = sha(source.with_suffix('.json'))
        with np.load(source, allow_pickle=False) as archive:
            prop.extend(archive['proprio'])
            visual.extend(archive['visual'])
    proprio, vision = np.array(prop), np.array(visual)
    training = np.array([r['split'] == 'train' for r in selected])
    train = np.array(selected, dtype=object)[training]
    observed = np.array(selected, dtype=object)[~training]
    roles = sorted({role(r) for r in train})
    assert set(role(r) for r in observed) <= set(roles)
    common = np.c_[np.array([[role(r) == key for key in roles] for r in selected]), proprio]
    targets = np.array([r['class_name'] == 'held' for r in selected], dtype=int)
    shuffled = donor_order(train)
    weight = weights(train, targets[training])
    models, measurements, predictions = {}, {}, {}
    designs = (common, np.c_[common, vision], np.c_[common, vision])
    for arm, design in zip(ARMS, designs, strict=True):
        source = design[training].copy()
        if arm == ARMS[2]:
            source[:, -vision.shape[1]:] = vision[training][shuffled]
        model = fit(source, targets[training], weight)
        models[arm] = model
        probabilities = predict(model, design[~training])
        predictions[arm] = probabilities
        by_task = {}
        for task in range(10):
            use = np.array([r['task'] == task for r in observed])
            by_task[str(task)] = measure(observed[use], targets[~training][use], probabilities[use])
        measurements[arm] = dict(validation=measure(observed, targets[~training], probabilities), by_task=by_task,
                                 train=measure(train, targets[training], predict(model, source)))
    predictions = [{**r, 'held_probability': {arm: float(predictions[arm][i]) for arm in ARMS}}
                   for i, r in enumerate(observed)]
    swaps = [[train[i]['episode'], train[i]['frame'], train[i]['task'], train[i]['target'],
              train[j]['episode'], train[j]['frame']] for i, j in enumerate(shuffled)]
    out = HERE / f'grasp_alignment_readout_CPU_{os.environ["SLURM_JOB_ID"]}'
    out.mkdir()
    write(out / 'heads.json', dict(roles=roles, models=models))
    write(out / 'verified.json', dict(lock=sha(EXECUTION), input_proofs=proofs, train_rows=int(training.sum()),
                                      validation_rows=int((~training).sum()), plus_training_inputs=0,
                                      additional_policy_updates=0, new_closed_loop_rollouts=0,
                                      validation_predictions=predictions, training_permutation=swaps,
                                      metrics=measurements, heads_sha=sha(out / 'heads.json')))
    print('Readout independent clean validation', {a: v['validation'] for a, v in measurements.items()}, flush=True)


def fixture():
    sample_poses = np.repeat(np.arange(20)[:, None], 8, axis=1)
    actions = np.repeat(np.arange(20)[:, None], 7, axis=1)
    old = causal_features(sample_poses, actions, 5)
    actions[5:] += 999
    sample_poses[6:] += 999
    np.testing.assert_array_equal(old, causal_features(sample_poses, actions, 5))
    assert (old[-HISTORY:] == [False, False, False, True, True, True, True, True]).all()
    train = [dict(episode=e, task=e//8, target='cup') for e in range(24)]
    order = donor_order(train)
    assert all(train[i]['episode'] != train[j]['episode'] and role(train[i]) == role(train[j])
               for i, j in enumerate(order))
    y = np.arange(len(train)) % 2
    x = np.c_[y, np.zeros(len(y))]
    model = fit(x, y, weights(train, y))
    assert measure(train, y, predict(model, x))['episode_balanced_accuracy'] > .99
    print('Causal history, matching, and readout solver verified')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    actions = {f.__name__: f for f in (freeze, collect, score, fixture)}
    parser.add_argument('action', choices=actions)
    actions[parser.parse_args().action]()
