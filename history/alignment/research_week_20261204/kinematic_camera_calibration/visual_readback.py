"""Audit paired absolute and differential errors from the fixed visual readout."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from . import visual


def summarize(source):
    result = read(source / 'verified.json')
    fit = read(source / 'fit.json')
    assert result['lock'] == fit['lock'] == sha(visual.LOCK)
    assert result['checkpoint'] == fit['checkpoint'] == sha(source / 'head.npz')
    assert result['fit'] == sha(source / 'fit.json')
    partition = read(visual.sweep.prior.MANIFEST)['tasks']
    assert set(fit['train_episodes']) == {e for row in partition.values() for e in row['train']}
    assert set(result['validation_episodes']) == {e for row in partition.values() for e in row['validation']}
    assert fit['transformed_training_frames'] == fit['plus_training_inputs'] == result['plus_training_inputs'] == 0
    assert result['new_policy_updates'] == result['new_policy_rollouts'] == 0
    paired = defaultdict(dict)
    for row in result['per_landmark']:
        identity = tuple(row[k] for k in ('task', 'episode', 'frame', 'landmark'))
        assert row['condition'] not in paired[identity]
        paired[identity][row['condition']] = row
    analysis = defaultdict(list)
    for identity, by_condition in paired.items():
        if 'clean' not in by_condition:
            continue
        initial = by_condition['clean']
        baseline_guess = np.array(initial['estimate_xy'])
        for condition, transform in visual.WARP.items():
            if condition == 'clean' or condition not in by_condition:
                continue
            new = by_condition[condition]
            target = visual.transformed(initial['true_xy'], transform)
            np.testing.assert_allclose(target, new['true_xy'], atol=1e-7, rtol=0)
            expected = visual.transformed(baseline_guess, transform)
            got = np.array(new['estimate_xy'])
            assert abs(np.linalg.norm(target - got) - new['distance_px']) < 1e-7
            analysis[condition, identity[-1]].append([new['distance_px'], np.linalg.norm(expected - got),
                                                        np.linalg.norm(expected - baseline_guess)])
    summary = []
    metrics = ('absolute_landmark_error', 'change_consistency_error', 'no_motion_response')
    for (condition, landmark), pairs in sorted(analysis.items()):
        x = np.asarray(pairs)
        summary.append(dict(condition=condition, landmark=landmark, paired_frames=len(x),
                            median_px=dict(zip(metrics, np.median(x, axis=0).tolist(), strict=True)),
                            q90_px=dict(zip(metrics, np.quantile(x, .9, axis=0).tolist(), strict=True))))
    write(source / 'paired_visual_readback.json', dict(source=sha(source / 'verified.json'), fit=sha(source / 'fit.json'),
                                                          metrics=summary, source_checkpoint=result['checkpoint'],
                                                          locked_visual_gate=result['gate_passed'], plus_training_inputs=0))
    for row in summary:
        print(row['condition'], row['landmark'], row['paired_frames'],
              ' / '.join(f'{value:.2f}' for value in row['median_px'].values()))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    summarize(parser.parse_args().source)
