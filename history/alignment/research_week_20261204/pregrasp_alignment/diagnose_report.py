"""Summarize exact archived replay decomposition without using new outcomes."""

import json
from pathlib import Path
import sys

import numpy as np
from v33.common import sha, write


def main(folder):
    tasks=[json.loads((folder/f'task_{t}/verified.json').read_text()) for t in range(10)]
    rows=[r for task in tasks for r in task['rows']]
    assert len({x['case'] for x in rows})==len(rows)==40
    tab={}
    for key in ('reset','trigger','contact'):
        chosen=[r for r in rows if key in r['points']]
        cols=('track_cm','geometry_cm','perception_cm','total_cm','target_change_cm')
        tab[key]={}
        for cat in sorted({r['category'] for r in chosen})+['All']:
            subset=[r['points'][key] for r in chosen if cat=='All' or r['category']==cat]
            tab[key][cat]=dict(n=len(subset),**{k:float(np.mean([np.linalg.norm(r[k]) for r in subset])) for k in cols})
    later=[r for r in rows if r['case']=='plus_t08_c2_v0_i07'][0]
    result=dict(rows=rows,component_mean_norm_cm=tab,moka_sensor=later,archived_rollouts=40,new_scores=0,
                shards={str(p):sha(p) for p in folder.glob('task_*/verified.json')})
    write(folder/'verified.json',result)
    print(tab,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
