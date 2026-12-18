"""Measure uncertainty across clean episodes for the frozen noise policies."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def compare(path):
    source = path.read_bytes()
    result = json.loads(source)
    assert result['no_model_updates'] and result['no_plus_inputs']
    alternatives = ('antithetic_future_flow', 'independent_future_flow')
    episodes = defaultdict(list)
    for row in result['rows']:
        episodes[row['episode']].append([row['base'], *[row['methods'][k]['loss'] for k in alternatives]])
    values = np.stack([np.mean(part, axis=0) for part in episodes.values()])
    assert len(result['rows']) == 142 and values.shape == (71, 3, 2) and np.isfinite(values).all()
    draws = np.random.default_rng(394).integers(0, len(values), size=(20000, len(values)))
    output = {}
    for numerator, reference, name in ((1, 0, 'antithetic_vs_native'), (2, 0, 'independent_vs_native'),
                                       (1, 2, 'antithetic_vs_independent')):
        a, b = values[:, numerator], values[:, reference]
        difference = 100 * (a.mean(0) / b.mean(0) - 1)
        resampled = 100 * (a[draws].mean(1) / b[draws].mean(1) - 1)
        output[name] = dict(relative_percent=difference.tolist(),
                            episode_bootstrap_95_percent=np.quantile(resampled, (.025, .975), axis=0).T.tolist(),
                            episode_wins=(a < b).sum(0).tolist())
    return dict(source=str(path), source_sha256=sha256(source).hexdigest(), windows=142, episodes=71,
                metrics=['full eight commands', 'first four commands'], metric='normalized continuous-action MAE',
                absolute={name: values[:, i].mean(0).tolist() for i, name in enumerate(('native', *alternatives))},
                paired=output, new_optimizer_updates=0, new_closed_loop_scores=0)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = compare(args.source)
    with args.output.open('x') as stream:
        json.dump(data, stream, indent=2)
        stream.write('\n')
    print(json.dumps(data['paired'], indent=2))
