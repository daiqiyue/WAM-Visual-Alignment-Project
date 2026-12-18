"""Compare the fixed uniform route across three archived continuation orders."""

from collections import defaultdict
import csv
from pathlib import Path
import random
from statistics import mean, quantiles

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write


HERE = Path(__file__).resolve().parent
INDEPENDENT = HERE.parent/'independent_registration/results_all_orders'
ORIGINAL = HERE/'development_7592859/verified.json'
LOCK = HERE/'development_execution.json'


def summarise(rows):
    differences = [r['uniform']-r['router'] for r in rows]
    tasks = defaultdict(list)
    for row, delta in zip(rows,differences,strict=True):
        tasks[row['task']].append(delta)
    assert len(tasks)==10 and len({len(v) for v in tasks.values()})==1
    effects = [mean(tasks[t]) for t in range(10)]
    randomizer = random.Random(46)
    draws = [mean(randomizer.choices(effects,k=10))*100 for _ in range(20_000)]
    interval = quantiles(draws,n=40,method='inclusive')
    return dict(trials=len(rows),native=sum(r['native'] for r in rows),router=sum(r['router'] for r in rows),
                uniform=sum(r['uniform'] for r in rows),
                paired_gain=sum(d>0 for d in differences),paired_loss=sum(d<0 for d in differences),
                task_cluster_95pp=[interval[0],interval[-1]])


def run():
    orders = INDEPENDENT/'paired_cases.csv'
    proof = read(INDEPENDENT/'verified.json')
    available = read(ORIGINAL)
    assert available['lock']==sha(LOCK) and available['live_rollouts']==proof['exact_start_across_orders']==140
    assert proof['plus_training_inputs']==available['plus_training_inputs']==0
    rows = {r['case']:r for r in available['rows']}
    fixed = {}
    for path in (HERE/'live').glob('GPU_*/*/router/verified.json'):
        row = read(path)
        cid = row['case']
        assert cid not in fixed and row['execution']==sha(LOCK)
        selected = row['decision']['choices']['uniform']
        assert selected==rows[cid]['uniform_actor']
        fixed[cid] = dict(actor=selected,first=row['first'],sha256=sha(path))
    assert len(fixed)==len(rows)==140
    result, seen = [], set()
    with orders.open(newline='') as stream:
        for row in csv.DictReader(stream):
            cid, order = row['case'], int(row['order'])
            assert order in (0,1,2) and (order,cid) not in seen
            seen.add((order,cid))
            selected = fixed[cid]['actor']
            receipt = Path(row[selected+'_receipt'])
            actor = read(receipt)
            native = read(Path(row['native_receipt']))
            reference = read(Path(row['router_receipt']))
            assert actor['first']==reference['first']==native['first']==fixed[cid]['first']
            assert actor['order']==reference['order']==native['order']==order and actor['case']==cid
            assert int(actor['success'])==int(row[selected])
            assert int(native['success'])==int(row['native']) and int(reference['success'])==int(row['router'])
            if order==0:
                assert int(actor['success'])==rows[cid]['uniform_counterfactual']
            result.append(dict(case=cid,order=order,task=int(row['task']),category=row['category'],
                               native=int(row['native']),router=int(row['router']),uniform=int(actor['success']),
                               source_selected_actor=selected,source_receipt=str(receipt),source_action_sha256=actor['assets']['actions.npy']))
    assert len(result)==len(seen)==420
    by_order = {}
    for o in [0,1,2,'pooled']:
        trial_set = [r for r in result if o=='pooled' or r['order']==o]
        categories = {r['category'] for r in trial_set}|{'OOD'}
        by_order[str(o)] = {c:summarise([r for r in trial_set if r['category']==c or c=='OOD' and r['category']!='Clean'])
                            for c in sorted(categories)}
    output = HERE/'uniform_cross_order_readback.json'
    write(output,dict(sources={str(p):sha(p) for p in (Path(__file__),LOCK,ORIGINAL,orders,INDEPENDENT/'verified.json')},
        observed_actor_decision_starts=140,exact_start_verified_trials=420,new_direct_rollouts=0,
        estimand='Identical current images and instruction imply the same trained gate decision. Reuse the verified '
                 'closed-loop trajectory of the selected actor for each continuation order.',
        fixed_gate_receipts={cid:r['sha256'] for cid,r in fixed.items()},metrics=by_order,rows=result))
    print({k:{c:v[c] for c in ('Clean','OOD')} for k,v in by_order.items()},flush=True)


if __name__=='__main__':
    run()
