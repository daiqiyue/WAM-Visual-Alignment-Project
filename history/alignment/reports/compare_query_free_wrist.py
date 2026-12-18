"""Compare a completed query-free prefix to the archived best same-case wrist policy."""

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .pair_native_10k import FIELDS, ROOT, load, sha


def compare(size):
    reference = ROOT/'v146_wrist_correspondence_scale/development/verified_scaling_prefix_clean20_plus120.json'
    source = ROOT/f'v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus{size}.json'
    best, experiment = load(reference), load(source)
    assert best['complete'] and experiment['metrics']['Plus']['cases']==size
    old = {r['case_id']:r for r in best['rows']}
    rows=[]
    for current in experiment['rows']:
        prior=old[current['case_id']]
        assert all(prior[k]==current[k] for k in FIELDS)
        rows.append(dict(**{k:current[k] for k in FIELDS},query_free=current['candidate'],
                         correspondence=prior['score']['aligned10k'],native=current['native']))
    result={}
    for label in ('Clean','Plus','Light Conditions','Background Textures','Sensor Noise'):
        sample=[r for r in rows if r['category']==label or (label=='Plus' and r['suite']=='plus')]
        assert sample
        by_task=defaultdict(list)
        for row in sample:
            by_task[row['task_index']].append(row['query_free']-row['correspondence'])
        task=np.asarray([(sum(v),len(v)) for v in by_task.values()])
        draws=np.random.default_rng(205).integers(0,len(task),size=(10_000,len(task)))
        totals=task[draws].sum(axis=1)
        result[label]=dict(total=len(sample),query_free=sum(x['query_free'] for x in sample),
                          correspondence=sum(x['correspondence'] for x in sample),native=sum(x['native'] for x in sample),
                          wins=[x['case_id'] for x in sample if x['query_free']>x['correspondence']],
                          losses=[x['case_id'] for x in sample if x['query_free']<x['correspondence']],
                          task_cluster_descriptive95=(np.quantile(100*totals[:,0]/totals[:,1],[.025,.975])).tolist())
    dest=ROOT/f'reports/query_free_vs_correspondence_plus{size}.json'
    if not dest.exists():
        import json
        with dest.open('x') as f:
            json.dump(dict(utc=datetime.now(timezone.utc).isoformat(),full_protocol=size==120,
                           all_cases_previously_exposed=True,metrics=result,rows=rows,
                           sources={str(p):sha(p) for p in (reference,source)}),f,indent=2)
            f.write('\n')
    print({k: (v['query_free'],v['correspondence'],v['native'],v['total'],v['task_cluster_descriptive95']) for k,v in result.items()})


if __name__=='__main__':
    import argparse

    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('plus_cases',type=int,choices=(80,100,120))
    compare(cli.parse_args().plus_cases)
