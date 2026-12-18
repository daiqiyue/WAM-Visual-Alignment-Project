"""Validate geometry on clean held-out objects, then screen frozen native actions."""

from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from v33.common import digest, now, sha, write
from v390_directional_camera_attention import attention as parent_attention
from v390_directional_camera_attention import screen as parent
from . import attention as links


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
ARM, FRACTIONS = links.ARM, links.FRACTIONS
RUN_ARMS = (ARM,)
read, gallery = parent.read, parent.gallery
CHECKED = parent.checked


def preflight():
    stereo = links.stereo
    measure, source = stereo.measure.PLAN, stereo.ARCHIVE / 'validation.npz'
    recorded = read(stereo.ARCHIVE / 'completed.json')
    assert sha(source) == recorded['sources'][str(source)]
    rows = read(measure)['rows']['validation']
    episodes = {x['episode_index']: x for x in read(links.DATASET)['episodes'] if x['split'] == 'validation'}
    bank = links.rigs()
    tests = []
    with np.load(source, allow_pickle=False) as loaded:
        for row, state in zip(rows, loaded['states'], strict=True):
            episode = row['window']['episode_index']
            entry = episodes[episode]
            np.testing.assert_array_equal(state[:10], np.eye(10)[entry['task_index']])
            if not all(v in row['views'] for v in stereo.VIEWS):
                continue
            coords = [row['views'][v]['target']['center'] for v in stereo.VIEWS]
            assert len(coords) == 2 and np.all((np.asarray(coords) >= 0.) & (np.asarray(coords) < 1.))
            ids = links.patch_id(np.floor(np.asarray(coords) * links.GRID).astype(int))
            matrix = links.geometry(state[10:16], *bank[entry['instruction']])
            correct = float(matrix[tuple(ids)])
            wrong = float(links.shifted(matrix)[tuple(ids)])
            tests.append(dict(episode=episode, frame=row['window']['frame'], scores=[correct, wrong],
                              active_links=int(np.count_nonzero(matrix))))
    assert len(tests) == 47 and len({x['episode'] for x in tests}) == 24
    scores = np.asarray([x['scores'] for x in tests])
    tested = len(tests)
    passed = bool(np.mean(scores[:, 0] > 0) >= .8 and np.mean(scores[:, 0]) > np.mean(scores[:, 1]))
    receipt = dict(scope='isolated original clean object correspondence, labels only for verification',
                   windows=tested, episodes=24, supported=(scores > 0).sum(0).tolist(),
                   mean_score=scores.mean(0).tolist(), passed=passed,
                   order=['calibrated', 'wrong_partner'], rows=tests,
                   sources={str(f): sha(f) for f in (measure, source, stereo.ARCHIVE / 'completed.json')})
    assert not (BASE / 'geometry_preflight.json').exists()
    write(BASE / 'geometry_preflight.json', receipt)
    assert passed, 'Calibrated patch pairs failed preregistered clean verification'
    return receipt


def freeze():
    assert not PLAN.exists()
    links.fixture()
    reference = parent.checked()
    geometry_receipt = preflight()
    observed = parent.observation(reference['fixture'])
    support = links.geometry(observed['proprio'][:6], *links.rigs()[observed['instruction']])
    assert np.count_nonzero(support) > 0
    files = (Path(__file__), BASE / 'attention.py', BASE / 'development.py', BASE / 'geometry_preflight.json',
             links.CALIBRATION, links.PLANES, links.AXES, links.DATASET, Path(links.stereo.__file__),
             Path(links.stereo.camera.__file__), parent.PLAN, Path(parent.__file__), Path(parent_attention.__file__),
             *sorted(BASE.glob('*.sbatch')))
    plan = {k: reference[k] for k in ('checkpoint', 'fixture', 'validation', 'input_hashes', 'optimizer_updates',
                                     'plus_inputs_for_selection', 'clean_tolerance', 'required_clean_successes')}
    plan.update(utc=now(), blocks=links.BLOCKS, fractions=FRACTIONS,
                camera_route='positive reciprocal cross-view links only between current camera tokens',
                sigma_token_cells=links.SIGMA, heights_m=links.HEIGHTS.tolist(),
                fixture_queries=int(support.any(0).sum() + support.any(1).sum()),
                fixture_links=int(np.count_nonzero(support)), sources={str(f): sha(f) for f in files})
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)
    print('LOCKED_CALIBRATED_VIDEO_LINKS', plan['identity_sha256'], geometry_receipt['supported'], flush=True)


@torch.no_grad()
def memory(runtime, current, seed, arm, strength, trace=None):
    assert arm == ARM
    with links.attenuate(runtime.e.transformer, current, strength, trace):
        return parent.native.memory(runtime, current, seed)


def write_screen(path, value):
    if Path(path).name == 'intervention_check.json':
        plan = checked()
        value = {k: v for k, v in value.items() if k != 'external_keys'}
        value.update(selected_rows=plan['fixture_queries'], active_correspondences=plan['fixture_links'])
    write(path, value)


@contextmanager
def branch():
    with patch.multiple(parent, BASE=BASE, PLAN=PLAN, ARM=ARM, FRACTIONS=FRACTIONS, memory=memory, write=write_screen):
        yield


def checked():
    with branch():
        return CHECKED()


def audit(job):
    with branch():
        parent.audit(job)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('freeze', 'run', 'audit'))
    p.add_argument('job', nargs='?')
    opts = p.parse_args()
    if opts.stage == 'freeze':
        freeze()
    elif opts.stage == 'audit':
        audit(opts.job)
    else:
        with branch():
            parent.run()
