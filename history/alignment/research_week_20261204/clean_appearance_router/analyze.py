"""Compute paired, task-clustered uncertainty after all development rollouts."""

from collections import Counter
from pathlib import Path

import numpy as np

from research_week_20261204.scene_retrieval_alignment import full_panel as panel

HERE=Path(__file__).resolve().parent


def compare(rows,control):
    values=np.array([r['success']-r[control] for r in rows],dtype=float)
    groups=np.array([int(r['task']) for r in rows])
    assert set(groups)==set(range(10))
    task_effect=np.array([values[groups==k].mean() for k in range(10)])
    assert np.isclose(task_effect.mean(),values.mean())
    rng=np.random.default_rng(78)
    draws=task_effect[rng.integers(0,10,(20000,10))].mean(axis=1)
    ci=np.quantile(draws,[.025,.975])*100
    return dict(wins=int((values>0).sum()),losses=int((values<0).sum()),delta_points=float(values.mean()*100),
                ci95_points=ci.tolist(),task_delta_points=(task_effect*100).tolist())


def main():
    base=HERE/'development_results'
    result=panel.read(base/'verified.json')
    proof=panel.read(HERE/'development_lock.json')
    assert result['lock']==panel.sha(HERE/'development_lock.json') and result['csv']==panel.sha(base/'cases.csv')
    assert not result['plus_training_inputs'] and not proof['plus_training_inputs']
    assert len(result['rows'])==len({r['case'] for r in result['rows']})==140
    assert all(panel.sha(Path(p))==h for p,h in proof['sources'].items())
    analysis={}
    for cat in (*panel.CATEGORIES,'OOD'):
        rows=[r for r in result['rows'] if r['category']==cat or (cat=='OOD' and r['category']!='Clean')]
        analysis[cat]=dict(native=compare(rows,'native'),retrieval=compare(rows,'retrieval'),
                           route_count=dict(Counter(r['choice'] for r in rows)))
    tables=result['tables']
    gap=100*(tables['Clean']['success']/tables['Clean']['n']-tables['OOD']['success']/tables['OOD']['n'])
    native_gap=100*(tables['Clean']['native']/tables['Clean']['n']-tables['OOD']['native']/tables['OOD']['n'])
    panel.write(base/'analysis.json',dict(source=panel.sha(base/'verified.json'),paired=analysis,clean_to_ood_gap_points=gap,
                                        native_clean_to_ood_gap_points=native_gap,cluster='task',scope='exposed development'))
    text=['# Paired development results','',
          '| Evaluation | Appearance router | Native v184 | Frozen retrieval | Routed to retrieval |',
          '|---|---:|---:|---:|---:|']
    for cat,tab in tables.items():
        text.append(f"| {cat} | {tab['success']}/{tab['n']} | {tab['native']}/{tab['n']} | {tab['retrieval']}/{tab['n']} | {tab['routed_retrieval']}/{tab['n']} |")
    ood=analysis['OOD']['native']
    lo,hi=ood['ci95_points']
    text.extend(('',f"Across OOD cases the router rescued {ood['wins']} native failures and lost {ood['losses']} native successes. "
                 f"The paired difference was {ood['delta_points']:+.2f} percentage points. The descriptive 95% task-cluster bootstrap interval was [{lo:+.2f}, {hi:+.2f}] points.",
                 '',f'The native clean-to-OOD gap was {native_gap:.2f} points. The router gap was {gap:.2f} points. These were the fixed previously exposed development cases across ten tasks.',
                 '','[Per-case results](cases.csv) · [Task-cluster analysis](analysis.json)'))
    (base/'findings.md').write_text('\n'.join(text)+'\n')
    print(tables,analysis['OOD'],f'gap={gap:.2f} points',flush=True)


if __name__=='__main__':
    main()
