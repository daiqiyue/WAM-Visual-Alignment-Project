"""Report fully paired observations separately from GPU and fit status."""

from collections import Counter
from pathlib import Path
import sys

from research_week_20261204.scene_retrieval_alignment.full_panel import read, sha, write

HERE = Path(__file__).resolve().parent


def summary(folder):
    files = sorted(folder.glob('task_*/episode_*.json'))
    counts, ids = Counter(),set()
    for file in files:
        row = read(file)
        e,outcomes = row['episode'],row['outcomes']
        assert file.stem==f'episode_{e}' and e not in ids and row['donor']!=e
        assert len(row['start'])==3 and len(row['init'])==7 and set(outcomes)=={'native','retrieval'}
        assert all(o['chunks']==(o['steps']+7)//8 and o['success'] in (0,1) for o in outcomes.values())
        ids.add(e)
        counts[row['split']] += 1
        counts['native_success'] += outcomes['native']['success']
        counts['retrieval_success'] += outcomes['retrieval']['success']
        counts['discordant'] += outcomes['native']['success']!=outcomes['retrieval']['success']
    approved = folder/'approved.json'
    return dict(job=folder.name.split('_')[-1],pairs=len(ids),rows=dict(counts),verified_tasks=len(list(folder.glob('task_*/verified.json'))),
                final_proof=sha(approved) if approved.exists() else None)


if __name__=='__main__':
    folders = sorted(x for pattern in ('paired_*','smoke_*','recovered_smoke_*') for x in HERE.glob(pattern) if x.is_dir())
    all_runs = {p.name:summary(p) for p in folders}
    target = Path(sys.argv[1]).absolute()
    write(target,dict(runs=all_runs,plus_training_inputs=0))
    for name,stats in all_runs.items():
        print(name,stats)
