"""Calibrate the cast detector on original clean frames and test frozen actions."""

from argparse import ArgumentParser
from contextlib import contextmanager
import os
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from v33.common import digest, now, sha, write
from v386_clean_sensor_calibration import screen as shared
from . import filter


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
SOURCE = BASE.parent / 'v368_clean_robust_background'
ATLAS = SOURCE / 'clean_external_atlas.npz'
read = shared.read


def sites():
    proof = read(SOURCE / 'verified.json')
    assert proof['source_train_episodes'] == 308
    assert proof['plus_inputs'] == proof['optimizer_updates'] == 0
    assert proof['artifact_sha256'] == sha(ATLAS)
    with np.load(ATLAS, allow_pickle=False) as data:
        return {text: filter.anchors(low, high, allowed) for text, low, high, allowed in zip(
            data['instructions'].tolist(), data['low'], data['high'], data['allowed'], strict=True)}


def freeze():
    assert not PLAN.exists()
    cv2.setNumThreads(1)
    filter.fixture()
    reference = read(shared.REFERENCE)
    sources = (Path(__file__), Path(filter.__file__), Path(shared.__file__), ATLAS, SOURCE / 'verified.json',
               shared.REFERENCE, shared.MANIFEST, Path(reference['action_reference']), BASE / 'development.py',
               BASE / 'diagnostic.py', *sorted(BASE.glob('*.sbatch')))
    support = {text: len(tiles) for text, tiles in sites().items()}
    assert len(support) == 10 and all(n >= filter.MIN_TILES for n in support.values())
    plan = dict(utc=now(), checkpoint=reference['checkpoint'], groups=reference['groups'],
                validation=reference['validation'], action_reference=reference['action_reference'],
                clean_margin=reference['clean_limit'], anchor_tiles=support, only_camera='external',
                fit_source='original clean train only; fixed atlas geometry chosen previously on clean validation',
                gate='at least four tiles and 75% agreement, at least 25% vote residual shrinkage, clean maximum plus 2',
                operation='bounded global opponent RGB offset, exact per-pixel integer RGB sum preserved',
                optimizer_updates=0, plus_inputs=0, sources={str(p): sha(p) for p in sources})
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)
    print('LOCKED_CLEAN_COLOR_CAST', plan['identity_sha256'], support, flush=True)


@contextmanager
def branch():
    with patch.multiple(shared, BASE=BASE, PLAN=PLAN, filter=filter, train_atlas=_train_atlas):
        yield


def checked():
    with branch():
        return shared.checked()


def artifact():
    with branch():
        return shared.artifact()


def _train_atlas():
    bounds = read(shared.artifact())['bounds']
    static = sites()
    assert static.keys() == bounds.keys()
    return {text: (static[text], row['maximum']) for text, row in bounds.items()}


def train_atlas():
    with branch():
        return _train_atlas()


def modify(current, bounds):
    with branch():
        return shared.modify(current, bounds)


def fit():
    from v6.data import Windows

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and 'SLURM_JOB_ID' in os.environ
    cv2.setNumThreads(1)
    plan, static = checked(), sites()
    source = Windows('train')
    eligible = {row['episode_index']: row for row in source.episodes}
    bounds, seen = {}, {}
    for task, group in plan['groups'].items():
        text = group['instruction']
        scores = {'fit': [], 'calibrate': []}
        for row in group['episodes']:
            episode = row['episode']
            origin = eligible[episode]
            assert origin['split'] == 'train' and origin['task_index'] == int(task) and origin['instruction'] == text
            assert episode not in seen and len(set(row['frames'])) == 4
            table, frames = source.episode(episode)
            assert len(table) == len(frames['image']) == origin['length']
            stats = [filter.estimate(frames['image'][frame], static[text])[0] for frame in row['frames']]
            scores[row['role']].extend(stats)
            seen[episode] = dict(role=row['role'], task=int(task), frames=row['frames'], scores=stats)
        bounds[text] = dict(typical=float(np.median(scores['fit'])), maximum=max(scores['calibrate']))
        print('ORIGINAL_CLEAN_COLOR_CAST', task, len(scores['fit']), len(scores['calibrate']), bounds[text], flush=True)
    assert set(seen) == set(eligible) and len(seen) == 308
    assert sum(r['role'] == 'fit' for r in seen.values()) == 234
    out = BASE / f"CPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    file = out / 'bounds.json'
    write(file, dict(plan=plan['identity_sha256'], bounds=bounds))
    write(BASE / 'fit_receipt.json', dict(utc=now(), job=os.environ['SLURM_JOB_ID'], plan=plan['identity_sha256'],
          artifact=str(file), sha256=sha(file), episodes=seen, windows=1232, anchor_sha256=sha(ATLAS),
          optimizer_updates=0, plus_inputs=0, validation_inputs=0))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('freeze', 'fit', 'run', 'audit'))
    cli.add_argument('args', nargs='*')
    args = cli.parse_args()
    with branch():
        {'freeze': freeze, 'fit': fit, 'run': shared.run, 'audit': shared.audit}[args.mode](*args.args)
