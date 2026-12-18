"""Read back the locked fresh-initialization panel without judging partial panels."""

from argparse import ArgumentParser
from collections import Counter
import csv
from statistics import median

from research_week_20261204.scene_retrieval_alignment import full_panel as panel
from .analyze import compare
from .fresh_panel_plan import ARMS, HERE, LOCK, checked_lock, verified_arms
from .route_diagnostic import usage


def collect(report=False):
    plan = checked_lock()
    progress = Counter()
    rows = []
    for case in plan['cases']:
        arms = verified_arms(case)
        progress.update(arms.keys())
        if len(arms) != 3:
            continue
        routed = arms['router']
        rows.append(dict(case=case['case_id'],task=case['task_index'],category=case['category'],
                         row=case['spec']['init_state_id'],variant=case['spec'].get('name','clean'),
                         native=arms['native']['success'],retrieval=arms['retrieval']['success'],
                         success=routed['success'],choice=routed['choice'],score=routed['score'],
                         native_steps=arms['native']['steps'],retrieval_steps=arms['retrieval']['steps'],
                         router_steps=routed['steps'],native_end=arms['native']['termination_reason'],
                         retrieval_end=arms['retrieval']['termination_reason'],
                         router_end=routed['termination_reason'],
                         native_job=arms['native']['job'],retrieval_job=arms['retrieval']['job'],
                         router_job=routed['job'],start=routed['first']['physics'],
                         **{f'{arm}_{metric}':arms[arm][metric] for arm in ARMS for metric in
                            ('first_chunk_ms','median_chunk_ms','peak_policy_process_allocated_bytes')}))
    counts = dict(paired_cases=len(rows),expected_cases=210,verified_arms=dict(progress),
                  expected_arms=plan['planned_rollouts'],plan=panel.sha(LOCK))
    print(counts,flush=True)
    if not report:
        return
    assert len(rows) == 210 and all(progress[arm] == 210 for arm in ARMS)
    out = HERE/'fresh_panel_results'
    out.mkdir(exist_ok=False)
    table = out/'paired_cases.csv'
    with table.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    analysis = {}
    for category in (*panel.CATEGORIES,'OOD'):
        subset = [r for r in rows if r['category'] == category or (category == 'OOD' and r['category'] != 'Clean')]
        analysis[category] = dict(n=len(subset),router=sum(r['success'] for r in subset),
            native=sum(r['native'] for r in subset),retrieval=sum(r['retrieval'] for r in subset),
            routed=sum(r['choice'] == 'retrieval' for r in subset),
            compared_to_native=compare(subset,'native'),compared_to_retrieval=compare(subset,'retrieval'))
    clean,ood = analysis['Clean'],analysis['OOD']
    gap = {arm:100*(clean[arm]/clean['n']-ood[arm]/ood['n']) for arm in ARMS}
    runtime = {arm:dict(median_first_chunk_ms=median(r[f'{arm}_first_chunk_ms'] for r in rows),
                       median_of_episode_median_chunk_ms=median(r[f'{arm}_median_chunk_ms'] for r in rows),
                       peak_policy_process_allocated_bytes=max(r[f'{arm}_peak_policy_process_allocated_bytes'] for r in rows))
               for arm in ARMS}
    panel.write(out/'analysis.json',dict(coverage=counts,groups=analysis,clean_minus_ood_pp=gap,
        conditional_random_route=usage(rows),runtime=runtime,
        interval='descriptive 95% task-cluster percentile bootstrap, 20000 draws, RNG 78',
        scope=plan['scope'],training_seed_count=1,plus_training_inputs=0,case_table=panel.sha(table)))
    lines = ['# Frozen policy comparison on new initialization rows','',
             '| Conditions | Native v184 | Frozen DINOv2 retrieval | Appearance router |',
             '|---|---:|---:|---:|']
    for name,values in analysis.items():
        cells = ' | '.join(f"{values[arm]}/{values['n']}" for arm in ARMS)
        lines.append(f'| {name} | {cells} |')
    for arm,title in [('native','native v184'),('retrieval','fixed retrieval')]:
        effect = ood[f'compared_to_{arm}']
        lo,hi = effect['ci95_points']
        lines.extend(('',f"Relative to {title}, OOD gained {effect['wins']} and lost {effect['losses']} paired cases. "
                       f"The change was {effect['delta_points']:+.1f} points with a descriptive task-cluster interval of "
                       f"[{lo:+.1f}, {hi:+.1f}]."))
    lines.extend(('',f"The router's own clean-to-OOD gap was {gap['router']:.1f} points.",
                  '', 'The 210 cases use three independent initialization rows in 70 fixed environments across ten tasks. '
                  'The perturbation variants were used during development. Each arm is one frozen training instance.',
                  '', '[Paired cases](paired_cases.csv) · [Per-category and paired statistics](analysis.json)'))
    (out/'findings.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--final',action='store_true')
    collect(cli.parse_args().final)
