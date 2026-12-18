"""Fit matched clean readouts for the two physical finger contact points."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from v318_original_grasp_events import labels as clean

from ..background_carry_correction.early_visual import RetryRangeFile
from ..camera_geometry_gate.qualify import ALIGN, read, sha, write
from ..heldout_reporting.grasp_alignment_readout import EXECUTION as PRETRAINED
from . import pinch_labels


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'visual_lock.json'
PENALTY = .1
OFFSETS = np.r_[np.zeros((1, 3)), np.eye(3) * .025, -np.eye(3) * .025]
ARMS = ('mean', 'proprio', 'visual', 'shuffled')


def role(row):
    return row['task'], row['role']


def clean_rows(proof):
    assert proof['lock'] == sha(pinch_labels.LOCK) and proof['plus_training_inputs'] == 0
    rows = []
    for name, digest in proof['sources'].items():
        path = Path(name)
        assert sha(path) == digest
        rows.extend(r for r in read(path)['rows'] if 'points_local_m' in r)
    assert len(rows) == len({r['episode'] for r in rows})
    assert len(rows) == sum(v['usable'] for v in proof['summary'].values())
    return sorted(rows, key=lambda r: (r['task'], r['episode']))


def freeze(label_proof):
    rows = clean_rows(read(label_proof))
    groups = defaultdict(list)
    for r in rows:
        if r['split'] == 'train':
            groups[role(r)].append(r)
    priors = {f'{key[0]}/{key[1]}': dict(center=np.mean([r['object_position_m'] for r in items], axis=0).tolist(),
                endpoints=np.mean([r['points_world_m'] for r in items], axis=0).tolist(),
                count=len(items)) for key, items in groups.items()}
    earlier = read(PRETRAINED)
    digests = {p: h for p, h in earlier['sources'].items() if Path(p).name in {
        'model.safetensors', 'config.json', 'geometry.py', 'visual_fit.py', 'extract.py', 'range_h5.py'}
        or 'v142_projected_grasp' in p}
    assert any(Path(p).name == 'model.safetensors' for p in digests)
    paths = (Path(__file__), HERE / 'visual_protocol.md', HERE / 'VISUAL.sbatch', HERE / 'FIT_VISUAL.sbatch',
             label_proof, pinch_labels.LOCK, clean.PLAN, Path(clean.__file__))
    digests.update({str(path): sha(path) for path in paths})
    assert all(sha(Path(p)) == h for p, h in digests.items())
    write(LOCK, dict(sources=digests, label_proof=str(label_proof), priors=priors, penalty=PENALTY, arms=list(ARMS),
                     rows=len(rows), shuffle_seed=61208, required_margin_m=.002,
                     translation_screen_margin_m=.002, plus_training_inputs=0))


def checked():
    lock = read(LOCK)
    assert lock['plus_training_inputs'] == 0 and lock['penalty'] == PENALTY and lock['arms'] == list(ARMS)
    assert all(sha(Path(p)) == h for p, h in lock['sources'].items())
    return lock


def image_features(grid, now, anchor, calibration):
    from ..local_grasp_likelihood.geometry import project, sample_grid

    points = anchor + OFFSETS
    appearances, masks = [], []
    for j, key in enumerate(('external', 'wrist')):
        uv, valid = project(points, now, calibration, key)
        appearances.append(sample_grid(grid[j], uv, valid).ravel())
        masks.append(valid)
    return np.concatenate(appearances), np.concatenate(masks)


def extract(folder, shard):
    import h5py

    from ..grasp_offset_transfer.visual_fit import IMAGE_KEYS, Vision, load_calibration, setup, sha_frame

    lock = checked()
    all_rows = clean_rows(read(Path(lock['label_proof'])))
    assert len(all_rows) == lock['rows']
    allocation = setup()
    vision, calibration = Vision(), load_calibration()
    specs = clean.checked()['tasks']
    output = {}
    for task in range(shard, 10, 2):
        rows = [r for r in all_rows if r['task'] == task and f'{task}/{r["role"]}' in lock['priors']]
        if not rows:
            continue
        spec = specs[str(task)]
        by_id = {r['episode']: r for r in spec['records']}
        common, descriptors, signatures = [], [], []
        with RetryRangeFile(spec['url'], byte_limit=320*1024**2) as stream, h5py.File(stream, 'r') as db:
            for r in rows:
                record = by_id[r['episode']]
                assert record['split'] == r['split'] and record['raw_demo'] == r['raw_demo']
                demo = db['data'][record['raw_demo']]
                frame = r['frame']
                obs = np.r_[demo['obs/ee_states'][frame], demo['obs/gripper_states'][frame]]
                images = [np.ascontiguousarray(demo[f'obs/{name}'][frame][::-1, ::-1]) for name in IMAGE_KEYS]
                anchor = np.asarray(lock['priors'][f'{task}/{r["role"]}']['center'])
                feature, mask = image_features(vision.grid(images), obs, anchor, calibration[task])
                common.append(np.r_[obs, r['close'] - frame, mask])
                descriptors.append(feature)
                signatures.append(sha_frame(np.stack(images), obs))
            network_bytes = stream.downloaded
        file = folder / f'task_{task}.npz'
        with file.open('xb') as fp:
            np.savez_compressed(fp, proprio=np.stack(common), appearance=np.stack(descriptors))
        receipt = file.with_suffix('.json')
        write(receipt, dict(lock=sha(LOCK), features=sha(file), rows=rows, fingerprints=signatures, network_bytes=network_bytes))
        output.update({str(file): sha(file), str(receipt): sha(receipt)})
        print('Verified original clean pinch images', task, len(rows), flush=True)
    write(folder / f'shard_{shard}.json', dict(lock=sha(LOCK), sources=output, shard=shard, job=allocation['JobId']))


def fit(x, y):
    center = np.mean(x, axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-6] = 1.
    mean = np.mean(y, axis=0)
    design = (x - center) / scale
    n = len(design)
    # Dual ridge avoids a large appearance-covariance matrix.
    dual = np.linalg.solve(design @ design.T / n + np.eye(n) * PENALTY, y - mean)
    slope = design.T @ dual / n
    return dict(center=center.tolist(), scale=scale.tolist(), mean=mean.tolist(), slope=slope.tolist())


def infer(model, x):
    return (x - model['center']) / model['scale'] @ model['slope'] + model['mean']


def shuffled_order(rows, seed):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[role(r)].append(i)
    mapping = np.arange(len(rows))
    rng = np.random.default_rng(seed)
    for ids in groups.values():
        if len(ids) < 2:
            continue
        costs = rng.random((len(ids), len(ids)))
        np.fill_diagonal(costs, np.inf)
        recipients, donors = linear_sum_assignment(costs)
        mapping[np.asarray(ids)[recipients]] = np.asarray(ids)[donors]
    return mapping


def measure(true, prediction):
    truth_axis = true[:, 1] - true[:, 0]
    pred_axis = prediction[:, 1] - prediction[:, 0]
    divisor = np.maximum(np.linalg.norm(truth_axis, axis=1) * np.linalg.norm(pred_axis, axis=1), 1e-10)
    angle = np.degrees(np.arccos(np.clip(np.sum(truth_axis * pred_axis, axis=1) / divisor, -1, 1)))
    end = np.linalg.norm(true - prediction, axis=2).mean(1)
    center = np.linalg.norm(true.mean(1) - prediction.mean(1), axis=1)
    return dict(endpoint_m=end, center_m=center, axis_deg=angle)


def evaluate(folder):
    lock = checked()
    sources = {}
    for shard in (0, 1):
        receipt = read(folder / f'shard_{shard}.json')
        assert receipt['lock'] == sha(LOCK) and receipt['shard'] == shard
        assert not receipt['sources'].keys() & sources.keys()
        sources.update(receipt['sources'])
    assert all(sha(Path(p)) == h for p, h in sources.items())
    prop, images, rows = [], [], []
    for task in range(10):
        path = folder / f'task_{task}.npz'
        if str(path) not in sources:
            continue
        item = read(path.with_suffix('.json'))
        assert item['features'] == sources[str(path)]
        rows.extend(item['rows'])
        with np.load(path, allow_pickle=False) as cached:
            prop.extend(cached['proprio'])
            images.extend(cached['appearance'])
    declared = clean_rows(read(Path(lock['label_proof'])))
    assert rows == [r for r in declared if f'{r["task"]}/{r["role"]}' in lock['priors']]
    train = np.array([r['split'] == 'train' for r in rows])
    a = np.array(rows, dtype=object)
    roles = sorted({role(r) for r in a[train]})
    onehot = np.array([[role(r) == key for key in roles] for r in rows])
    common = np.c_[onehot, prop]
    images = np.asarray(images)
    prior = np.array([lock['priors'][f'{r["task"]}/{r["role"]}']['endpoints'] for r in rows])
    truth = np.array([r['points_world_m'] for r in rows])
    delta = (truth - prior).reshape(len(rows), 6)
    permutation = shuffled_order(a[train], lock['shuffle_seed'])
    val = a[~train]
    predictions = {'mean': prior[~train]}
    heads = {}
    per_arm = dict(proprio=(common[train], common[~train]), visual=(np.c_[common[train], images[train]], np.c_[common[~train], images[~train]]),
                   shuffled=(np.c_[common[train], images[train][permutation]], np.c_[common[~train], images[~train]]))
    for arm, (training, validation) in per_arm.items():
        heads[arm] = fit(training, delta[train])
        predictions[arm] = prior[~train] + infer(heads[arm], validation).reshape(len(val), 2, 3)
    frames = {arm: measure(truth[~train], p) for arm, p in predictions.items()}
    metrics = {arm: {metric: float(np.mean(value)) for metric, value in estimates.items()} for arm, estimates in frames.items()}
    gate = all(metrics[base]['endpoint_m'] - metrics['visual']['endpoint_m'] >= lock['required_margin_m']
               and metrics['visual']['axis_deg'] <= metrics[base]['axis_deg'] for base in ('proprio', 'shuffled'))
    translation_gate = all(metrics[base]['center_m'] - metrics['visual']['center_m'] >= lock['translation_screen_margin_m']
                           for base in ('mean', 'proprio', 'shuffled'))
    write(folder / 'heads.json', dict(lock=sha(LOCK), roles=roles, priors=lock['priors'], models=heads))
    write(folder / 'verified.json', dict(lock=sha(LOCK), no_plus_training_inputs=True, policy_rollouts=0,
        train_samples=int(train.sum()), validation_samples=len(val), readout_gate=gate,
        translation_readout_gate=translation_gate, metrics=metrics, sources=sources,
        within_role_shuffled=int(np.count_nonzero(permutation != np.arange(len(permutation)))),
        validation=[dict(row, estimates={arm: p[i].tolist() for arm, p in predictions.items()}) for i, row in enumerate(val)]))
    print('Clean surface alignment readouts', metrics, 'full gate', gate, 'translation gate', translation_gate, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'extract', 'evaluate'))
    parser.add_argument('--root', type=Path)
    parser.add_argument('--labels', type=Path)
    parser.add_argument('--shard', type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze(args.labels.resolve())
    elif args.mode == 'extract':
        extract(args.root.resolve(), args.shard)
    else:
        evaluate(args.root.resolve())
