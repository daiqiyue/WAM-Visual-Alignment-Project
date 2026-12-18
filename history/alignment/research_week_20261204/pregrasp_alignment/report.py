"""Verify the complete paired screen and apply its locked criterion."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

from v33.common import sha
from .anchors import ARMS


def read(path):
    return json.loads(path.read_text())


def main(out):
    entries=[read(out/f'task_{t}/verified.json') for t in range(10)]
    assert all(sha(path)==sig for q in entries for path,sig in q['sources'].items())
    rows=[r for q in entries for r in q['rows']]
    indices={(r['episode'],r['arm']):r for r in rows}
    ids={e for q in entries for e in q['validation']}
    assert len(indices)==len(rows)==len(ids)*len(ARMS)==280
    assert set(indices)=={(e,a) for e in ids for a in ARMS}
    assert not {int(e) for q in entries for e in q['train_schedule']} & ids
    scores={}
    for a in ARMS:
        mine=[indices[e,a] for e in ids]
        scores[a]=dict(n=len(mine),success=sum(r['success'] for r in mine),acquired=sum(r['acquired'] for r in mine),
                       changes=sum(r['commands']!=indices[r['episode'],'base']['commands'] for r in mine),
                       gains=sorted(r['episode'] for r in mine if r['success'] and not indices[r['episode'],'base']['success']),
                       losses=sorted(r['episode'] for r in mine if not r['success'] and indices[r['episode'],'base']['success']))
    base=scores['base']
    approved={}
    for a in ('visual','oracle'):
        m=scores[a]
        approved[a]=m['success']>=base['success']+3 and m['success']>scores['wrist']['success'] and m['acquired']>=base['acquired']
    assert base['success']==53
    fields=('task','episode','arm','source','executed','success','acquired','stable_contact','target_displacement_cm','commands')
    with (out/'cases.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    result=dict(scores=scores,qualified=approved,new_plus_rollouts=0,completed_clean_replays=280,
                task_counts=dict(Counter(r['task'] for r in rows if r['arm']=='base')),
                cases=sha(out/'cases.csv'))
    (out/'verified.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
