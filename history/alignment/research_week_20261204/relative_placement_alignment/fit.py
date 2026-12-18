"""Learn a causal residual on the clean pre-release object-to-receiver vector."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from research_week_20261204.camera_geometry_gate.qualify import ALIGN, read, sha, write
from research_week_20261204.local_grasp_likelihood.geometry import project, sample_grid
from research_week_20261204.scene_visual.vision import estimate


HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
REGISTRY = WEEK / 'release_orientation/components_7576694/verified.json'
SCENE = WEEK / 'scene_visual/GPU_7557977'
SCENE_MODEL = SCENE / 'models.json'
SCENE_VALIDATION = SCENE / 'validation_predictions.json'
SPLIT = ALIGN.parent / 'dataset_split_v3.json'
CALIBRATION = ALIGN / 'v142_projected_grasp/completed.json'
RAW_PLAN = ALIGN / 'v320_contact_lead_visual_probe/plan.json'
ENCODER = ALIGN / 'assets/facebook/dinov2-with-registers-base'
PLAN = HERE / 'execution.json'
ARMS = ('nominal', 'proprio', 'current', 'temporal', 'shuffled')
PENALTIES = (0.01, 0.1, 1., 10.)
OFFSETS = np.array([[0., 0., 0.], [.02, 0., 0.], [-.02, 0., 0.], [0., .02, 0.], [0., -.02, 0.]])


def registered_rows():
    source = read(REGISTRY)
    assert source['plus_inputs'] == 0 and source['events'] == {'train': 273, 'validation': 59}
    partition = {r['episode_index']: (r['task_index'], r['split']) for r in read(SPLIT)['episodes']}
    rows = []
    for path, digest in source['assets'].items():
        path = Path(path)
        assert sha(path) == digest
        data = read(path)
        for row in data['rows']:
            assert partition[row['episode']] == (data['task'], row['split'])
            key = '/'.join((str(data['task']), *row['goal']))
            first, observed = row['states']
            assert first['frame'] == 0 and observed['frame'] < row['release'] <= observed['frame'] + 8
            rows.append(dict(row, task=data['task'], role=key))
    assert Counter(r['split'] for r in rows) == source['events']
    ids = [(r['episode'], r['release'], r['role']) for r in rows]
    assert len(ids) == len(set(ids))
    return sorted(rows, key=lambda r: (r['task'], r['episode'], r['release'], r['role']))


def freeze():
    rows = registered_rows()
    support = defaultdict(set)
    for row in rows:
        if row['split'] == 'train':
            support[row['role']].add(row['episode'])
    roles = sorted(r for r in support if len(support[r]) >= 5)
    eligible = [r for r in rows if r['role'] in roles and r['states'][1]['frame'] >= 8]
    scene = read(SCENE / 'verified.json')
    assert scene['train'] == 308 and scene['val'] == 70
    assert all(sha(p) == scene['assets'][str(p)] for p in (SCENE_MODEL, SCENE_VALIDATION))
    paths = (REGISTRY, SPLIT, RAW_PLAN, CALIBRATION, SCENE / 'verified.json', SCENE_MODEL, SCENE_VALIDATION,
             Path(__file__), HERE / 'protocol.md', HERE / 'GPU.sbatch',
             WEEK / 'grasp_offset_transfer/visual_fit.py', WEEK / 'scene_visual/vision.py',
             WEEK / 'local_grasp_likelihood/geometry.py', ALIGN / 'v315_raw_camera_probe_recovery/extract.py',
             ENCODER / 'config.json', ENCODER / 'model.safetensors')
    write(PLAN, dict(sources={str(p): sha(p) for p in paths}, roles=roles, arms=list(ARMS),
                     allowed_frame_offsets=[-8, 0], input_uses_future=False, plus_training_inputs=0,
                     supports={r: len(support[r]) for r in roles},
                     eligible_events=dict(Counter(r['split'] for r in eligible)),
                     excluded_events=dict(Counter(r['split'] for r in rows if r not in eligible))))
    print(read(PLAN)['eligible_events'], len(roles), 'clean placement roles', flush=True)


def grasp_priors(rows):
    groups = defaultdict(list)
    for row in rows:
        state = row['states'][1]
        pose = np.asarray(state['pose'], dtype=float)
        local = Rotation.from_rotvec(pose[3:6]).inv().apply(np.asarray(state['subject']) - pose[:3])
        groups[row['role']].append(local)
    return {key: np.median(local, axis=0) for key, local in groups.items()}


def relation(grid, pose, held, receiver, cameras):
    # Local normalized patch contrast and its spatial derivatives in the global XY plane.
    points = (np.stack((held, receiver))[:, None] + OFFSETS[None]).reshape(-1, 3)
    local = []
    for view, name in enumerate(('external', 'wrist')):
        uv, visible = project(points, pose, cameras, name)
        features = sample_grid(grid[view], uv, visible).reshape(2, len(OFFSETS), -1)
        features = features[0] - features[1]
        local.extend((features[0], features[1] - features[2], features[3] - features[4], visible.astype(float)))
    return np.concatenate(local)


def inputs(role, roles, grasp_local, receiver, now, previous, now_grid, previous_grid, cameras, lead):
    # The role and lead come from the registered clean donor's own command schedule.
    step = Rotation.from_rotvec(now[3:6])
    held = now[:3] + step.apply(grasp_local)
    before = previous[:3] + Rotation.from_rotvec(previous[3:6]).apply(grasp_local)
    nominal = held - receiver
    index = np.zeros(len(roles))
    index[roles.index(role)] = 1.
    state = np.r_[nominal, held - before, step.as_matrix()[:, :2].ravel(),
                  now[6:8], now[6:8] - previous[6:8], receiver, lead / 8., index]
    current = relation(now_grid, now, held, receiver, cameras)
    past = relation(previous_grid, previous, before, receiver, cameras)
    return dict(nominal=nominal[:2], state=state, current=current, temporal=np.r_[current, current - past])


def collect(rows, roles, grasp, vision, mode):
    import h5py
    from research_week_20261204.grasp_offset_transfer.visual_fit import load_calibration, sha_frame
    from research_week_20261204.scene_visual.validate import RangeFile

    source = read(RAW_PLAN)['tasks']
    models = read(SCENE_MODEL)
    saved = read(SCENE_VALIDATION) if mode == 'validation' else {}
    calibration = load_calibration()
    collected, hashes, totals = [], {}, {}
    for task in sorted({x['task'] for x in rows}):
        groups = defaultdict(list)
        for row in rows:
            if row['task'] == task:
                groups[row['episode']].append(row)
        config = source[str(task)]
        specs = {x['episode']: x for x in config['samples']}
        assert 'libero_10' in config['url'].lower() and 'libero-plus' not in config['url'].lower()
        with RangeFile(config['url'], byte_limit=440 * 1024**2) as stream, h5py.File(stream, 'r') as database:
            for episode, events in sorted(groups.items()):
                spec = specs[episode]
                demo = database['data'][spec['raw_demo']]
                assert spec['split'] == mode and all(e['raw_demo'] == spec['raw_demo'] for e in events)
                frames = {}
                for frame in sorted({0, *(x['states'][1]['frame'] - offset for x in events for offset in (0, 8))}):
                    pose = np.r_[demo['obs/ee_states'][frame], demo['obs/gripper_states'][frame]]
                    images = [np.ascontiguousarray(demo[f'obs/{key}'][frame][::-1, ::-1])
                              for key in ('agentview_rgb', 'eye_in_hand_rgb')]
                    frames[frame] = pose, vision.grid(images)
                    hashes[f'{episode}/{frame}'] = sha_frame(np.stack(images), pose)
                pose, first_grid = frames[0]
                model = models[str(task)]
                points = estimate(first_grid, pose, calibration[task], model, 'dino')
                if mode == 'validation':
                    assert saved[str(episode)]['task'] == task
                    np.testing.assert_allclose(points, saved[str(episode)]['dino'], atol=2e-6, rtol=0)
                receiver_by_name = dict(zip((entry['name'] for entry in model), points, strict=True))
                for row in events:
                    state = row['states'][1]
                    frame = state['frame']
                    now, now_grid = frames[frame]
                    prev, prev_grid = frames[frame-8]
                    np.testing.assert_array_equal(now, state['pose'])
                    receiver = receiver_by_name[row['goal'][2]]
                    x = inputs(row['role'], roles, grasp[row['role']], receiver, now, prev,
                               now_grid, prev_grid, calibration[task], row['release'] - frame)
                    delta = np.asarray(state['subject']) - np.asarray(state['receiver'])
                    collected.append(dict(episode=episode, frame=frame, role=row['role'], task=task,
                                          bilateral=state['bilateral'], target=delta[:2], **x))
            totals[str(task)] = stream.downloaded
        print(mode, 'task', task, 'episodes', len(groups), 'events', sum(map(len, groups.values())), flush=True)
    return collected, hashes, totals


def design(rows, arm, shuffle=False):
    state = np.stack([r['state'] for r in rows])
    if arm == 'proprio':
        return state
    visual = np.stack([r['current' if arm == 'current' else 'temporal'] for r in rows])
    if shuffle:
        groups = defaultdict(list)
        for index, row in enumerate(rows):
            groups[row['role']].append(index)
        order = np.arange(len(rows))
        for group in groups.values():
            order[group] = np.roll(group, 1)
        visual = visual[order]
    return np.column_stack((state, visual))


def fit_ridge(design_matrix, target, penalty):
    mean, deviation = design_matrix.mean(0), design_matrix.std(0).clip(.02)
    centered = (design_matrix - mean) / deviation
    intercept = target.mean(0)
    n, dimensions = centered.shape
    regularizer = penalty * n
    if n < dimensions:
        weights = centered.T @ np.linalg.solve(centered @ centered.T + np.eye(n) * regularizer, target - intercept)
    else:
        weights = np.linalg.solve(centered.T @ centered + np.eye(dimensions) * regularizer, centered.T @ (target - intercept))
    return dict(mean=mean, deviation=deviation, intercept=intercept, weights=weights, penalty=penalty)


def apply(model, x):
    return (x - model['mean']) / model['deviation'] @ model['weights'] + model['intercept']


def residual(rows):
    return np.stack([r['target'] - r['nominal'] for r in rows])


def choose(rows, arm):
    membership = {r['episode']: int.from_bytes(sha256(str(r['episode']).encode()).digest()[:4], 'little') % 5 for r in rows}
    errors = {p: [] for p in PENALTIES}
    for fold in range(5):
        train = [r for r in rows if membership[r['episode']] != fold]
        val = [r for r in rows if membership[r['episode']] == fold]
        assert set(r['episode'] for r in train).isdisjoint(r['episode'] for r in val)
        x, y = design(train, arm, shuffle=arm == 'shuffled'), residual(train)
        test, target = design(val, arm), residual(val)
        for penalty in PENALTIES:
            model = fit_ridge(x, y, penalty)
            errors[penalty].extend(np.linalg.norm(apply(model, test) - target, axis=1))
    score = {p: float(100 * np.mean(e)) for p, e in errors.items()}
    return min(score, key=score.get), score


def measure(rows, signals):
    truth = np.stack([r['target'] for r in rows])
    error = {a: np.linalg.norm(p - truth, axis=1) * 100 for a, p in signals.items()}
    subsets = {'all': np.ones(len(rows), dtype=bool), 'bilateral': np.array([r['bilateral'] for r in rows])}
    metrics = {}
    for group, include in subsets.items():
        metrics[group] = {a: dict(mean_cm=float(np.mean(e[include])), median_cm=float(np.median(e[include])),
                                  within_2cm=int(sum(e[include] < 2)), n=int(include.sum())) for a, e in error.items()}
    return error, metrics


def run():
    from research_week_20261204.grasp_offset_transfer.visual_fit import Vision, setup

    contract = read(PLAN)
    assert all(sha(Path(p)) == h for p, h in contract['sources'].items())
    assert contract['plus_training_inputs'] == 0 and not contract['input_uses_future']
    allocation = setup()
    out = HERE / f"GPU_{allocation['JobId']}"
    out.mkdir()
    rows = [r for r in registered_rows() if r['role'] in contract['roles'] and r['states'][1]['frame'] >= 8]
    train, val = ([r for r in rows if r['split'] == split] for split in ('train', 'validation'))
    assert set(r['episode'] for r in train).isdisjoint(r['episode'] for r in val)
    assert Counter(r['split'] for r in rows) == contract['eligible_events']
    grasp = grasp_priors(train)
    vision = Vision()
    train, fingerprints, traffic = collect(train, contract['roles'], grasp, vision, 'train')
    heads, cv = {}, {}
    for arm in ARMS[1:]:
        penalty, cv[arm] = choose(train, arm)
        heads[arm] = fit_ridge(design(train, arm, shuffle=arm == 'shuffled'), residual(train), penalty)
        print(arm, penalty, cv[arm], flush=True)
    checkpoint = out / 'models.json'
    write(checkpoint, dict(plan=sha(PLAN), roles=contract['roles'], grasp_offsets={r: v.tolist() for r,v in grasp.items()},
                           training_cv_cm=cv,
                           heads={a: {k: v.tolist() if isinstance(v, np.ndarray) else v for k,v in head.items()}
                                  for a,head in heads.items()}))
    val, validation_hashes, validation_traffic = collect(val, contract['roles'], grasp, vision, 'validation')
    assert fingerprints.keys().isdisjoint(validation_hashes)
    nominal = np.stack([r['nominal'] for r in val])
    signals = {'nominal': nominal, **{a: nominal + apply(head, design(val, a)) for a,head in heads.items()}}
    errors, metrics = measure(val, signals)
    observations = [
        dict(episode=r['episode'], frame=r['frame'], role=r['role'], task=r['task'], bilateral=r['bilateral'],
             target_xy=r['target'].tolist(), estimates={a: p[i].tolist() for a,p in signals.items()},
             error_cm={a: float(error[i]) for a,error in errors.items()})
        for i,r in enumerate(val)
    ]
    frame_receipt = out / 'frame_hashes.json'
    write(frame_receipt, dict(train=fingerprints, validation=validation_hashes))
    write(out / 'verified.json', dict(plan=sha(PLAN), allocation=allocation['JobId'],
               model_sha256=sha(checkpoint), frame_receipt_sha256=sha(frame_receipt), image_bytes=traffic,
               validation_image_bytes=validation_traffic, clean_fit_events=len(train),
               clean_fit_episodes=len({r['episode'] for r in train}), clean_validation_events=len(val),
               clean_validation_episodes=len({r['episode'] for r in val}), scores=metrics,
               validation=observations, plus_training_inputs=0, scored_rollouts=0))
    print(metrics, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'fit'))
    {'freeze': freeze, 'fit': run}[parser.parse_args().mode]()
