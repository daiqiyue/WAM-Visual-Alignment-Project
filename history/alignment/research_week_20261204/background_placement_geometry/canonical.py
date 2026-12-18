"""Join official tasks to clean the placement bank by the observed instruction."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.placement_pose_retrieval import expanded
from . import replay


HERE = replay.HERE
PLAN = HERE/'canonical_execution.json'
PANEL = HERE.parent/'independent_registration'
IDENTITY = HERE.parent/'motion_direct/clean_motion_weights.json'


def read_actor(row, identity):
    paths = Path(row['receipts']['router'])
    actor = read(paths)
    assert (actor['execution'],actor['case'],actor['order'],actor['success'])==(
        identity,row['case'],2,bool(row['router']))
    files = {name:paths.with_name(name+'.npy') for name in ('actions','initial_sim_state')}
    assert all(sha(path)==actor['assets'][name+'.npy'] for name,path in files.items())
    return dict(receipt=str(paths),actions=str(files['actions']),initial=str(files['initial_sim_state']),
                key=[actor['assets']['actions.npy'],actor['first']['post_warmup_simulator_state_sha256'],int(actor['success'])])


def handoff(orders, bank):
    acts = [np.load(orders[str(i)]['router']['actions'],allow_pickle=False) for i in range(3)]
    horizons = {}
    for index in (0,1):
        common = min(len(acts[index]),len(acts[2]))
        diff = np.flatnonzero(np.any(acts[index][:common]!=acts[2][:common],axis=1))
        first = int(diff[0]) if len(diff) else None
        with np.load(bank/'library.npz',allow_pickle=False) as demos:
            donors = [e for e in read(bank/'verified.json')['train_ids']
                      if first is not None and len(demos[f'e{e}_cmd'])==first
                      and np.array_equal(acts[2][:first,6],demos[f'e{e}_cmd'][:,6])]
        horizons[str(index)] = dict(shared_prefix=first,matching_donor_ids=donors)
    return horizons


def freeze():
    base = read(replay.PLAN)
    source = replay.previous.checked()
    files = {Path(__file__),HERE/'CANONICAL.sbatch',HERE/'canonical_protocol.md',replay.PLAN,HERE/'replay.py',IDENTITY,
             replay.POSE_LOCK,PANEL/'results_2/verified.json',Path(expanded.__file__)}
    third = read(PANEL/'results_2/verified.json')
    assert third['lock']==source['panel'] and third['scored_rollouts']==560
    assert all(row['order']==2 for row in third['rows'])
    by_id = {row['case']:row for row in third['rows']}
    task_by_text = read(IDENTITY)['instruction_map']
    assert set(task_by_text.values())==set(range(10))
    assert all(sha(Path(p))==h for p,h in read(replay.POSE_LOCK)['sources'].items())
    plan, geometry, clean_task_by_case, official_links, prefix = {}, {}, {}, {}, {}
    case_ids = set(base['pairs'])|set(base['pairs'].values())
    for cid in sorted(case_ids):
        original=source['cases'][cid]
        paths=dict(original['orders'],**{'2':{'router':read_actor(by_id[cid],source['panel'])}})
        canonical={read(Path(value['router']['receipt']))['first']['instruction'] for value in paths.values()}
        instruction,=canonical
        task=task_by_text[instruction]
        official=str(original['spec']['task_index'])
        assert official_links.setdefault(official,task)==task
        bank=expanded.original.LIBRARY/f'task_{task}'
        bank_path=bank/'verified.json'
        files.add(bank_path)
        if official not in geometry:
            _, exemplars=expanded.expanded_exemplars(task,read(bank_path))
            geometry[official]=replay.reference(exemplars)
        clean_task_by_case[cid]=task
        if cid in base['pairs']:
            files.add(bank/'library.npz')
            expected=read(bank_path)['bank']
            assert sha(bank/'library.npz')==expected
            prefix[cid]=handoff(paths,bank)
        for order in paths.values():
            files.update(Path(p) for p in order['router'].values() if isinstance(p,str))
        plan[cid]=dict(spec=original['spec'],orders=paths)
    assert all(clean_task_by_case[k]==clean_task_by_case[v] for k,v in base['pairs'].items())
    write(PLAN,dict(base,sources={str(p):sha(p) for p in files},train_geometry=geometry,
                    order_three_case_records=plan,clean_task_by_case=clean_task_by_case,
                    first_prefix_differences_versus_order_two=prefix,
                    orders=[0,1,2],original_diagnostic_scope_preserved=sha(replay.PLAN)))
    print('Locked geometry with instruction-checked roles',len(plan),'physical starts',
          sum(len(v) for v in geometry.values()),'role references',flush=True)


def run(shard, output):
    plan=read(PLAN)
    assert plan['orders']==[0,1,2] and plan['plus_training_inputs']==0
    with patch.object(replay,'PLAN',PLAN), patch.object(replay.previous,'checked',return_value={
        'cases':plan['order_three_case_records']
    }):
        replay.run(shard,output)


def report(root):
    plan=read(PLAN)
    cases=set(plan['pairs'])|set(plan['pairs'].values())
    rows=[json.loads(line) for part in root.glob('shard_*/rows.jsonl') for line in part.read_text().splitlines()]
    assert len(rows)==len(cases)*3==len({(r['case'],r['order']) for r in rows})
    assert {(r['case'],r['order']) for r in rows}=={(c,o) for c in cases for o in (0,1,2)}
    counts=defaultdict(Counter)
    for row in rows:
        category=row['category']
        outcome=row['result']['outcome']
        labels=['Clean'] if category=='Clean' else ['Background successful control' if outcome else 'Background unsuccessful']
        if category!='Clean' and row['order'] in (0,1):
            labels.append('Background original two orders')
        for field in labels:
            for m in row['result']['placement']:
                if not outcome and m['terminal']:
                    continue
                counts[field].update(placements=1,supported=int(m['supported']),previously_achieved=int(m['reached']))
                if m['supported']:
                    counts[field].update(acquired=int(m['acquired']),held_in_xy=int(m['ever_in_xy_when_held']),
                                         held_in_xyz=int(m['ever_in_both_when_held']),opening_inside=int(m['opening_inside']))
    write(root/'verified.json',dict(plan=sha(PLAN),counts=counts,rows=rows,scored_rollouts=0,plus_training_inputs=0))
    print(dict(counts),flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze','run','report'))
    cli.add_argument('out',type=Path,nargs='?')
    cli.add_argument('shard',type=int,nargs='?')
    args=cli.parse_args()
    if args.mode=='freeze':
        freeze()
    elif args.mode=='run':
        run(args.shard,args.out)
    else:
        report(args.out)
