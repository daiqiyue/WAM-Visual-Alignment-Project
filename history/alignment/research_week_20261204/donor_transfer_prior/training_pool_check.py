"""Test known donor intercepts on clean queries excluded from each fit."""

from collections import Counter, defaultdict
from pathlib import Path
import sys

from research_week_20261204.scene_retrieval_alignment.full_panel import read, sha, write
from .rank import fit, score


def main(root, out):
    tasks = defaultdict(list)
    sources = {}
    for task in range(10):
        path = root/f'task_{task}'/'verified.json'
        source = read(path)
        assert not source['plus_training_inputs']
        groups = defaultdict(list)
        for row in source['rows']:
            assert row['task']==task and row['donor']!=row['episode']
            assert row['episode'] in source['train'] and row['donor'] in source['train']
            groups[row['episode']].append(row)
        assert set(groups)==set(source['train'])
        for i,(eid,group) in enumerate(sorted(groups.items())):
            assert [r['rank'] for r in group]==[0,1,2]
            tasks[task].append(dict(task=task,episode=eid,candidates=group,fold=i%5))
        sources[str(path)] = sha(path)

    result = []
    for fold in range(5):
        train = [g for task in tasks.values() for g in task if g['fold']!=fold]
        held = [g for task in tasks.values() for g in task if g['fold']==fold]
        assert {g['episode'] for g in train}.isdisjoint(g['episode'] for g in held)
        controls = {arm:fit(train,use) for arm,use in (('geometry',False),('prior',True))}
        for g in held:
            row = dict(task=g['task'],episode=g['episode'],fold=fold,nearest=g['candidates'][0]['success'])
            for arm,model in controls.items():
                best = max(g['candidates'],key=lambda r:score(model,r['donor'],r['features']))
                row[arm] = best['success']
                row[f'{arm}_donor'] = best['donor']
            result.append(row)
    assert len(result)==len({r['episode'] for r in result})==308
    totals = {k:sum(r[k] for r in result) for k in ('nearest','geometry','prior')}
    differences = Counter(r['prior']-r['geometry'] for r in result)
    write(out,dict(totals=totals,prior_gains=differences[1],prior_losses=differences[-1],rows=result,sources=sources,
                   scope='Only original training queries with known donor bank. Folds withhold scored query outcomes.',plus_training_inputs=0))
    print(totals,differences,flush=True)


if __name__=='__main__':
    main(*(Path(x).absolute() for x in sys.argv[1:]))
