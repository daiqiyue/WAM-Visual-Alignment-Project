"""Summarize orientation across the original clean labels and archived releases."""

import json
from pathlib import Path
import sys

import numpy as np
from v33.common import sha, write


def main(out):
    folders=[out/f'task_{t}' for t in range(10)]
    counts,rows=[],[]
    training=[]
    for p in folders:
        train=json.loads((p/'train.json').read_text())
        audit=json.loads((p/'audit.json').read_text())
        assert sha(p/'train.json')==audit['train']
        counts.append(len(train['rows']))
        training.extend(train['rows'])
        rows.extend(audit['rows'])
    assert sum(counts)==799 and len({r['case'] for r in rows})==len(rows)==40
    held=[dict(case=r['case'],**s) for r in rows for s in r['samples']
          if s['lead']==0 and s['opens'] and s['held']]
    groups={key:[r for r in held if r['placed_at_terminal']==truth]
            for key,truth in [('goal_satisfied',True),('goal_failed',False)]}
    summary={}
    for k,items in groups.items():
        assert items
        values=['median_axis_error_deg','donor_axis_error_deg','donor_gripper_axis_error_deg']
        summary[k]=dict(n=len(items),**{v:float(np.median([r[v] for r in items])) for v in values},
                        median_xyz_error_cm=float(np.median([np.linalg.norm(r['position_delta_cm']) for r in items])))
    mug=[r for r in held if '_t04_' in r['case'] and r['goal'][1]=='porcelain_mug_1']
    ident={r['case'] for r in mug}
    missing_mug=[r['case'] for r in rows if '_t04_' in r['case'] and r['case'] not in ident]
    write(out/'verified.json',dict(rows=rows,train_late_samples=sum(counts),archived_cases=40,
               newly_replayed=sum(not r['reused_exact_replay'] for r in rows),new_policy_rollouts=0,
               release_groups=summary,repeated_mug=mug,missing_mug=missing_mug,
               train_proofs={str(p/'train.json'):sha(p/'train.json') for p in folders}))
    print(summary,mug,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
