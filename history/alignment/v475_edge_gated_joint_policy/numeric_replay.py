"""Diagnose first-frame score sensitivity with fixed clean RGB and fixed restarts."""

from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import sha, write
from v100_native_relation_evaluation.audit import ah

from . import evaluate as experiment


ROOT = Path(__file__).resolve().parent


def explicit_gray(raw):
    pixel = raw.astype(np.float64)
    gray = (pixel[..., 0] * .299 + pixel[..., 1] * .587 + pixel[..., 2] * .114) / 255.
    dy, dx = np.gradient(gray)
    return np.stack((dx, dy), axis=-1)


def integer_gray(raw):
    # Every decoded RGB value and per-pixel RGB median is an integer or half-integer.
    pixel = np.rint(raw.astype(np.float64) * 2).astype(np.int64)
    gray = pixel[..., 0] * 299 + pixel[..., 1] * 587 + pixel[..., 2] * 114
    dy, dx = np.gradient(gray.astype(np.float64))
    return np.stack((dx, dy), axis=-1)


def run():
    gate = experiment.gate.reference
    source = ROOT / 'verified_background.json'
    compare = experiment.read(ROOT / 'control_comparison.json')
    assert sha(source) == compare['sources'][str(source)]
    p = experiment.read(gate.PLAN)
    threshold = experiment.read(gate.CAL)['threshold']
    banks = {}
    sources = {str(source): sha(source), str(gate.PLAN): sha(gate.PLAN), str(gate.CAL): sha(gate.CAL)}
    for task in range(10):
        samples = [row for row in p['train'] if row['task'] == task]
        assert len(samples) == 6
        for sample in samples:
            for view in gate.edge.VIEWS:
                path = gate.edge.path_for(p['repo'], sample['episode'], view)
                assert sha(path) == p['sources'][str(path)]
        windows = [gate.edge.frames(p['repo'], sample['episode']) for sample in samples]
        banks[task] = tuple([pair[view] for pair in windows] for view in range(2))
    encoded = {str(task): [[ah(img) for img in view] for view in rgb] for task, rgb in banks.items()}
    native = gate.edge.gradient
    operations = dict(locked=native, explicit=explicit_gray, fixed_rgb_coefficients=integer_gray)
    profiles = {}
    for name, rule in operations.items():
        with patch.object(gate.edge, 'gradient', rule):
            profiles[name] = {task: tuple(gate.edge.profile(view) for view in views)
                              for task, views in banks.items()}
    archived = {r['case']: r for r in experiment.read(experiment.RECEIPT)['rows']}
    examined = []
    for case, entry in experiment.read(source)['rows'].items():
        observed = entry['task_region']
        raw = Path(observed['metadata']).with_name('first_current_before_guard.npz')
        assert sha(raw) == observed['first_capture_sha256']
        with np.load(raw, allow_pickle=False) as saved:
            images = tuple(saved[view] for view in gate.edge.VIEWS)
        old = archived[case]
        task = old['reference_task']
        outputs = {}
        for name, rule in operations.items():
            with patch.object(gate.edge, 'gradient', rule):
                result = gate.score(images, profiles[name][task])
            masks = [int(np.count_nonzero(actual[2] != base[2]))
                     for actual, base in zip(profiles[name][task], profiles['locked'][task], strict=True)]
            outputs[name] = dict(**result, active=result['weakest'] < threshold, changed_mask_pixels=masks)
        assert outputs['locked']['active'] == observed['gate_active']
        examined.append(dict(case=case, archived=old, modes=outputs))
    scores = {name: dict(
        changed_decisions=[r['case'] for r in examined if r['modes'][name]['active'] != r['modes']['locked']['active']],
        max_score_difference=max(abs(r['modes'][name]['weakest'] - r['modes']['locked']['weakest']) for r in examined))
        for name in operations}
    path = ROOT / 'numeric_replay.json'
    assert not path.exists()
    write(path, dict(sources=sources, frozen_policy_unchanged=True, posthoc_diagnostic=True, threshold=threshold,
                     fixed_clean_decoded_pixel_hashes=encoded, results=scores, cases=examined, new_rollouts=0,
                     optimizer_updates=0))
    print('FIRST_GATE_NUMERIC_REPLAY', scores)


if __name__ == '__main__':
    run()
