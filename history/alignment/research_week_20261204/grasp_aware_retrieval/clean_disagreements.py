"""Localize all clean outcome disagreements using existing executed commands."""
import csv
import json
import os
from pathlib import Path
import sys

from v291_refresh_failure_physics import replay
from simulator_logging import prepare_simulator_logging
from .selection import HERE, read, sha

W = HERE.parent
ROOT = W.parents[1]


def run(plan, out):
    manifest = read(plan)
    with (W/'initial_visual_grasp/results/paired_stages.csv').open() as f:
        targets = {r['case']:r['target'] for r in csv.DictReader(f) if r['arm']=='dino'}
    prepare_simulator_logging(out)
    sys.path.insert(0,str(replay.VENDOR))
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    root=replay.VENDOR/'libero/libero'
    results=[]
    for item in manifest['cases']:
        c=item['case']
        if c['category']!='Clean':
            continue
        cid=c['case_id']
        base=Path(item['base'])
        who=item['choices']['relation']
        path=item['known'].get(str(who))
        if path:
            new=Path(path)
        else:
            new,=HERE.glob(f'direct_*/{cid}/donor_{who}/verified.json')
        a,b=read(base),read(new)
        if a['success']==b['success']:
            continue
        key=c['spec']['base_task_name']
        inp=dict(case=c,target=targets[cid],initial=str(root/'init_files/libero_10'/(key+'.pruned_init')),
                 bddl=str(root/'bddl_files/libero_10'/(key+'.bddl')))
        for name,p,r in [('original',base,a),('relation',new,b)]:
            for movie,k in [('actions.npy','actions'),('initial_sim_state.npy','initial'),('metadata.json','metadata')]:
                assert sha(p.parent/movie)==r[k]
            dest=out/f'{cid}_{name}.json'
            record=dict(path=str(p.parent),score=bool(r['success']),steps=r['steps'],action_sha256=r['actions'])
            summary=replay.simulate(inp,record,dest)
            assert summary['same_recorded_outcome']
            timeline=read(dest)
            last=timeline['samples'][-1][-1]
            row=dict(case=cid,arm=name,success=r['success'],target=targets[cid],summary=summary,
                     remaining=[goal for goal,good in zip(timeline['goals'],last) if not good])
            results.append(row)
            print(row,flush=True)
    assert len(results)%2==0
    (out/'verified.json').write_text(json.dumps(dict(rows=results,n_pairs=len(results)//2),indent=2)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
