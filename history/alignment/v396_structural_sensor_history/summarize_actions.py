"""Reconcile the original action witness and compare both temporal rules."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
ARMS = ('original', 'median', 'structural')
PREVIOUS = BASE.parent / 'v395_causal_sensor_history/action_GPU_7242169/completed.json'


def collect():
    audited = BASE / 'verified.json'
    older, newer = [json.loads(f.read_bytes()) for f in (PREVIOUS, audited)]
    assert newer['optimizer_updates'] == newer['new_closedloop_scores'] == 0
    assert newer['cases'] == 40 and newer['windows'] == 160
    original_actions = {r['case']: r for r in older['rows']}
    cases = newer['rows']
    assert set(original_actions) == {r['case'] for r in cases}
    task_data = defaultdict(list)
    for case in cases:
        old = original_actions[case['case']]
        assert case['noise'] == old['noise'] and case['task'] == old['task']
        block = []
        for before, after in zip(old['measures'], case['windows'], strict=True):
            assert before['seed'] == after['seed'] and before['step'] == after['step']
            assert before['original'] == after['original']['action_error'] and after['original_distorted_action_exact']
            block.append([after[arm]['action_error'] for arm in ARMS])
        task_data[case['task']].append(np.mean(block, axis=0))
    clusters = np.asarray([np.mean(group, axis=0) for group in task_data.values()])
    assert clusters.shape == (10, 3, 2) and all(len(g) == 4 for g in task_data.values())
    scores = clusters.mean(0)
    rng = np.random.default_rng(396)
    draws = clusters[rng.integers(0, len(clusters), size=(20000, len(clusters)))].mean(1)
    relative = 100 * (draws[:, 1:] / draws[:, :1] - 1)
    windows = [w for case in cases for w in case['windows']]
    return dict(cases=40, windows=160, task_clusters=10, original_readback_exact=True,
                metric=['first four translation RMS', 'first four rotation RMS'], arms=ARMS,
                scores={key: scores[i].tolist() for i, key in enumerate(ARMS)},
                relative_percent={key: (100 * (scores[i] / scores[0] - 1)).tolist()
                                  for i, key in enumerate(ARMS[1:], 1)},
                task_bootstrap_95_percent={key: np.quantile(relative[:, i], (.025, .975), axis=0).T.tolist()
                                          for i, key in enumerate(ARMS[1:])},
                first_four_gripper_differences={key: sum(w[key]['gripper_delta'] for w in windows) for key in ARMS},
                image_modifications={key: sum(w[key]['image_changed'] for w in windows) for key in ARMS},
                per_family=newer['by_family'], scope='same-state policy decisions only, no new rollout scores',
                sources={str(f): sha256(f.read_bytes()).hexdigest() for f in (PREVIOUS, audited)})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    report = collect()
    with args.output.open('x') as file:
        json.dump(report, file, indent=2)
        file.write('\n')
    print(report['scores'], report['relative_percent'], report['task_bootstrap_95_percent'])
