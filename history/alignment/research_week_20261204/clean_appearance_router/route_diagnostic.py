"""Conditional random routing readback using the two scored actor trajectories."""

from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np

from research_week_20261204.scene_retrieval_alignment import full_panel as panel


HERE = Path(__file__).resolve().parent


def random_route(rows):
    rng = np.random.default_rng(704)
    written = defaultdict(list)
    for row in rows:
        written[row['category']].append(row)
    sampled = np.zeros(20000,dtype=int)
    mean = 0.
    groups = {}
    for category,part in sorted(written.items()):
        native = sum(r['native'] for r in part)
        retrieval_choices = sum(r['choice'] == 'retrieval' for r in part)
        counts = Counter(r['retrieval']-r['native'] for r in part)
        assert not set(counts).difference((-1,0,1))
        assert all(r['success'] == r[r['choice']] for r in part)
        average = native+retrieval_choices*(counts[1]-counts[-1])/len(part)
        mean += average
        trial = rng.multivariate_hypergeometric([counts[-1],counts[0],counts[1]],retrieval_choices,size=len(sampled))
        sampled += native+trial[:,2]-trial[:,0]
        groups[category] = dict(cases=len(part),retrieval_choices=retrieval_choices,
                                expected_successes=average,observed_successes=sum(r['success'] for r in part))
    observed = sum(r['success'] for r in rows)
    return dict(cases=len(rows),groups=groups,observed_successes=observed,random_route_expected_successes=mean,
                difference_points=100*(observed-mean)/len(rows),
                random_route_success_count_central95=np.quantile(sampled,[.025,.975],method='inverted_cdf').tolist(),
                draws=len(sampled),seed=704)


def usage(rows):
    return {label:random_route([row for row in rows if (row['category'] == 'Clean') == clean])
            for label,clean in [('Clean',True),('OOD',False)]}


if __name__ == '__main__':
    base = HERE/'development_results'
    src = base/'cases.csv'
    reference = panel.read(base/'verified.json')
    assert panel.sha(src) == reference['csv']
    with src.open(newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row.update({key:int(row[key]) for key in ('native','retrieval','success')})
    assert len(rows) == 140
    result = dict(scope='retrospective exposed development, no additional rollouts or fitting',
                  source=panel.sha(src),analysis=usage(rows))
    out = HERE/'development_random_route.json'
    assert not out.exists()
    panel.write(out,result)
    print(result,flush=True)
