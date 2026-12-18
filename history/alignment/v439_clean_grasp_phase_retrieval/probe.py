"""Test DINOv3 temporal features as a clean-only, frozen grasp-timing reference."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import os
from pathlib import Path

import numpy as np

from v33.common import ROOT as WORKSPACE
from v33.common import allocation, digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v332_spatial_teacher_transfer import probe as teacher


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
SPLIT = WORKSPACE / 'dataset_split_v3.json'
HELD = ROOT.parent / 'v435_frozen_grasp_agreement/plan.json'
LAG = 8
OFFSETS = (-24, -16, -10, -6, -3, -2, -1, 0, 4, 12)
LABELS = ('open', 'closing', 'closed')
MODES = ('frame', 'change', 'joint', 'proprio')
NEIGHBORS = 7
PARTS = 4
read = teacher.read


def sustained_start(closed, start, stop):
    return next((i for i in range(start, stop) if len(closed[i:i + 3]) == 3 and closed[i:i + 3].all()), None)


def label(actions, frame):
    close = np.asarray(actions[frame:frame + 8, 6]) < 0.5
    assert close.shape == (8,)
    if close[0]:
        return 2
    return int(sustained_start(close, 1, 4) is not None)


def episode_file(dataset, episode, artifact):
    return WORKSPACE / 'phase1/assets' / dataset / artifact / 'chunk-000' / f'episode_{episode:06}.parquet'


def freeze():
    import pandas as pd

    marks = np.zeros((25, 7))
    marks[:15, 6] = 1
    assert [label(marks, frame) for frame in (9, 13, 15)] == [0, 1, 2]
    baseline = read(HELD)
    assert baseline['new_updates'] == baseline['plus_inputs'] == 0
    manifest = read(SPLIT)
    sources = {str(path): sha(path) for path in (HELD, SPLIT, Path(__file__), ROOT / 'GPU.sbatch', ROOT / 'CPU.sbatch',
                                                Path(teacher.__file__), teacher.DINO3/'model.safetensors', teacher.DINO3/'config.json')}
    ordinary = defaultdict(set)
    for q in baseline['roster']:
        if q['regular']:
            ordinary[q['episode_index']].add(q['frame'])
    episodes = []
    for record in sorted(manifest['episodes'], key=lambda r: r['episode_index']):
        if record['split'] not in ('train', 'validation'):
            continue
        episode, length = record['episode_index'], record['length']
        file = episode_file(manifest['repo_id'], episode, 'data')
        sources[str(file)] = sha(file)
        actions = np.stack(pd.read_parquet(file, columns=['action'])['action'])
        assert actions.shape == (length, 7) and np.isfinite(actions).all()
        active = actions[:, 6] < 0.5
        event = next((i for i in range(3, length - 5) if not active[i - 3:i].any() and active[i:i + 3].all()), None)
        nearby = {event + i for i in OFFSETS} if event is not None else set()
        valid = sorted(t for t in nearby | ordinary[episode] if LAG <= t and t + 8 <= length)
        windows = [dict(frame=t, stage_offset=t-event if event is not None else None,
                        ordinary=t in ordinary[episode], label=label(actions, t)) for t in valid]
        if windows:
            episodes.append(dict(episode=episode, split=record['split'], task=record['task_index'], windows=windows))
    counts = Counter(r['split'] for r in episodes)
    assert counts == {'train': 308, 'validation': 71}, counts
    ordinary_count = sum(w['ordinary'] for r in episodes for w in r['windows'])
    assert ordinary_count == 142
    by_part = {str(i): [q for split in ('train', 'validation')
                       for q in [r for r in episodes if r['split'] == split][i::PARTS]] for i in range(PARTS)}
    plan = dict(shards=by_part, manifest_revision=manifest['revision'], dataset=manifest['repo_id'],
                features=('edge_magnitude', 'eight-step edge change', 'proprio'), sources=sources,
                original_clean_only=True, new_updates=0, plus_inputs=0, episodes=counts, lag=LAG,
                labels=LABELS, neighbors=NEIGHBORS, offsets=OFFSETS)
    plan['identity_sha256'] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)
    print('CLEAN_GRASP_REFERENCE_LOCKED', counts, sum(len(r['windows']) for r in episodes),
          plan['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == h for path, h in p['sources'].items())
    return p


def run(part):
    import torch
    from v6.data import Windows
    from wrappers.models import CurrentObservation

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    locked = checked()
    frozen = teacher.model_loader('v3')
    dataset = {k: Windows(k) for k in ('train', 'validation')}
    out = ROOT / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rows, features, changes, proprio = [], [], [], []
    for entry in locked['shards'][part]:
        ep, split = entry['episode'], entry['split']
        clips = dataset[split]
        record = next(r for r in clips.episodes if r['episode_index'] == ep)
        assert record['task_index'] == entry['task'] and record['split'] == split
        table, video = clips.episode(ep)
        needed = {int(w['frame']) - lag for w in entry['windows'] for lag in (0, LAG)}
        encoded = {}
        for frame in sorted(needed):
            state = np.asarray(table.iloc[frame]['observation.state'], dtype=np.float32)
            obs = CurrentObservation(video['image'][frame], video['wrist_image'][frame], state, record['instruction'])
            z = frozen(obs)['edge_magnitude']
            assert z.shape[0] == 2 and np.isfinite(z).all()
            encoded[frame] = z
        for w in entry['windows']:
            frame = w['frame']
            current, previous = encoded[frame], encoded[frame - LAG]
            state, older = (np.asarray(table.iloc[t]['observation.state'], dtype=np.float32) for t in (frame, frame - LAG))
            rows.append(dict(episode=ep, split=split, task=entry['task'], **w))
            features.append(current)
            changes.append(current - previous)
            proprio.append(np.concatenate((state, state - older)))
        if len(rows) // 250 > (len(rows) - len(entry['windows'])) // 250:
            print('CLEAN_GRASP_REFERENCE_WINDOWS', part, len(rows), flush=True)
    packed = out / 'reference.npz'
    np.savez_compressed(packed, frame=np.stack(features), change=np.stack(changes), proprio=np.stack(proprio))
    write(out / 'completed.json', dict(part=part, plan=locked['identity_sha256'], rows=rows,
                                       arrays_sha256=sha(packed), original_clean_only=True,
                                       no_updates=True, plus_inputs=0))


def standardized(archive):
    scale = np.std(archive, axis=0)
    minimum = np.percentile(scale[scale > 0], 10) if (scale > 0).any() else 1.0
    return np.maximum(scale, minimum)


def distance(train, validation):
    """Use one global train-only scale per camera, then average the views."""
    if train.ndim == 3:
        scale = np.maximum(np.sqrt(train.var(axis=0).mean(axis=-1)), 1e-6)
        z, q = train / scale[None, :, None], validation / scale[None, :, None]
    else:
        scale = standardized(train)
        z, q = train / scale, validation / scale
    z = z.reshape(len(train), -1).astype(np.float64)
    q = q.reshape(len(validation), -1).astype(np.float64)
    return np.maximum(0.0, (q*q).sum(1)[:, None] + (z*z).sum(1)[None, :] - 2 * q @ z.T) / z.shape[1]


def nearest(distances, training):
    episode = np.array([r['episode'] for r in training])
    outcomes = np.array([r['label'] for r in training])
    scores = []
    for d in distances:
        ordered = np.argsort(d, kind='stable')
        _, positions = np.unique(episode[ordered], return_index=True)
        ids = ordered[np.sort(positions)[:NEIGHBORS]]
        assert len(ids) == NEIGHBORS
        scores.append((np.bincount(outcomes[ids], minlength=3) / NEIGHBORS).tolist())
    return scores


def report(rows):
    results = {}
    for arm in MODES:
        scored = np.asarray([r['scores'][arm] for r in rows])
        actual = np.asarray([r['label'] for r in rows])
        predicted = scored.argmax(1)
        cm = np.zeros((3, 3), dtype=int)
        np.add.at(cm, (actual, predicted), 1)
        vote = scored[:, 1]
        positive = actual == 1
        comparisons = vote[positive, None] - vote[~positive][None, :]
        auc = float(((comparisons > 0).sum() + .5 * (comparisons == 0).sum()) / comparisons.size) if comparisons.size else None
        recalls = np.diag(cm) / np.maximum(1, cm.sum(axis=1))
        results[arm] = dict(confusion=cm.tolist(), close_auc=auc, close_recall=float(recalls[1]),
                            balanced_accuracy=float(np.mean(recalls[cm.sum(axis=1) > 0])),
                            premature_open_prediction=int(cm[0, 1]), all_open_reference=int(cm[0].sum()))
    return dict(windows=len(rows), episodes=len({r['episode'] for r in rows}), metrics=results)


def audit(*jobs):
    from threadpoolctl import threadpool_limits

    p = checked()
    assert len(jobs) == PARTS and len(set(jobs)) == PARTS
    rows, evidence = [], {}
    arrays = defaultdict(list)
    for part, job in enumerate(jobs):
        slurm_done(job)
        src = ROOT / f'GPU_{job}/completed.json'
        r = read(src)
        assert r['part'] == str(part) and r['plan'] == p['identity_sha256']
        assert r['no_updates'] and r['original_clean_only'] and r['plus_inputs'] == 0
        expected = [dict(episode=q['episode'], split=q['split'], task=q['task'], **w)
                    for q in p['shards'][str(part)] for w in q['windows']]
        assert r['rows'] == expected
        req = src.parent / 'reference.npz'
        assert sha(req) == r['arrays_sha256']
        with np.load(req, allow_pickle=False) as data:
            for kind in ('frame', 'change', 'proprio'):
                assert len(data[kind]) == len(expected) and np.isfinite(data[kind]).all()
                arrays[kind].append(data[kind])
        evidence[str(src)] = sha(src)
        rows.extend(expected)
    vectors = {k: np.concatenate(a, axis=0) for k, a in arrays.items()}
    index = defaultdict(list)
    for i, row in enumerate(rows):
        index[row['split'], row['task']].append(i)
    evaluation = []
    with threadpool_limits(limits=2):
        for task in range(10):
            a, b = (index[split, task] for split in ('train', 'validation'))
            training = [rows[i] for i in a]
            assert {r['episode'] for r in training}.isdisjoint({rows[i]['episode'] for i in b})
            distances = {key: distance(v[a], v[b]) for key, v in vectors.items()}
            distances['joint'] = .5 * (distances['frame'] + distances['change'])
            scores = {k: nearest(v, training) for k, v in distances.items()}
            for j, i in enumerate(b):
                evaluation.append(dict(**rows[i], scores={name: scores[name][j] for name in MODES}))
    results = dict(all=report(evaluation), ordinary=report([r for r in evaluation if r['ordinary']]),
                   close_at_two=report([r for r in evaluation if r['stage_offset'] == -2]),
                   stage_balanced=report([r for r in evaluation if r['stage_offset'] in OFFSETS]))
    out = ROOT / 'verified.json'
    assert not out.exists()
    write(out, dict(plan=p['identity_sha256'], only_original_clean=True, sources=evidence, actual_updates=0,
                    scored_rollouts=0, results=results, rows=evaluation))
    print('CLEAN_GRASP_REFERENCE_VERIFIED', {name: (d['windows'], d['metrics']) for name,d in results.items()}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='stage', required=True)
    modes.add_parser('freeze')
    modes.add_parser('run').add_argument('part', choices=tuple(str(i) for i in range(PARTS)))
    modes.add_parser('audit').add_argument('jobs', nargs=PARTS)
    args = vars(cli.parse_args())
    stage = args.pop('stage')
    if stage == 'audit':
        audit(*args['jobs'])
    else:
        {'freeze': freeze, 'run': run}[stage](**args)
