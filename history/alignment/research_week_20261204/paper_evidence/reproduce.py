"""Verify the two completed multi-order panels and tabulate their common scope."""

import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write


HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
FIRST = WEEK / 'independent_registration'
SECOND = WEEK / 'heldout_reporting'
OUTPUT = HERE / 'completed_panel_evidence'
FIRST_REPORT = FIRST / 'results_all_orders/verified.json'
SECOND_REPORT = SECOND / 'order_replication_results/verified.json'
SECOND_CSV = SECOND_REPORT.with_name('paired.csv')
FIRST_LOCK = FIRST / 'execution.json'
SECOND_LOCK = SECOND / 'order_replication_lock.json'
PARENT_LOCK = SECOND / 'confirmation_policy_lock.json'
ORDERS = (0, 1, 2)
DISPLAY = {
    'Clean': 'Clean',
    'Background Textures': 'Background texture',
    'Camera Viewpoints': 'Camera viewpoint',
    'Light Conditions': 'Lighting',
    'Objects Layout': 'Object layout',
    'Robot Initial States': 'Robot initial state',
    'Sensor Noise': 'Sensor noise',
    'Shared OOD': 'Six shared OOD categories',
}
CATEGORIES = tuple(k for k in DISPLAY if k not in ('Clean', 'Shared OOD'))


def normalize():
    first, second = read(FIRST_REPORT), read(SECOND_REPORT)
    first_lock, second_lock, parent = read(FIRST_LOCK), read(SECOND_LOCK), read(PARENT_LOCK)
    assert first['lock'] == sha(FIRST_LOCK) and second['lock'] == sha(SECOND_LOCK)
    assert second['parent'] == sha(PARENT_LOCK) and second['csv_sha256'] == sha(SECOND_CSV)
    assert first['plus_training_inputs'] == second['plus_training_inputs'] == 0
    assert (first_lock['seed'], first_lock['warmup_steps'], first_lock['step_limit']) == (
        parent['seed'], parent['warmup'], parent['step_limit']) == (7, 10, 520)
    checkpoints = {int(order): v['digest'] for order, v in first_lock['checkpoints'].items()}
    assert checkpoints == {0: parent['checkpoint']['digest'],
                           **{int(order): v['digest'] for order, v in second_lock['checkpoints'].items()}}
    first_rows = first['rows']
    with SECOND_CSV.open(newline='') as handle:
        second_rows = [dict(row, order=int(row['order']), task=int(row['task']),
                            native=int(row['native']), router=int(row['router']),
                            receipts={arm: row[f'{arm}_receipt'] for arm in ('native', 'router')})
                       for row in csv.DictReader(handle)]
    panels = {}
    receipts = {}
    for name, input_rows, cases in (('A', first_rows, first_lock['records']),
                                    ('B', second_rows, second_lock['cases'])):
        lookup, starts = {}, {}
        for row in input_rows:
            cid, order = row['case'], row['order']
            assert (cid, order) not in lookup and order in ORDERS
            assert (row['task'], row['category']) == (cases[cid]['case']['task_index'], cases[cid]['case']['category'])
            pair = {}
            for arm, path in row['receipts'].items():
                if arm not in ('native', 'router'):
                    continue
                p = Path(path)
                data = read(p)
                assert data['case'] == cid and data['condition'] == arm
                assert data['checkpoint'] == checkpoints[order] and int(data['success']) == row[arm]
                assert data['reason'] in ('simulator_success', '520_step_limit')
                receipts[str(p)] = sha(p)
                pair[arm] = data
            native, router = pair['native'], pair['router']
            assert native['first'] == router['first']
            actor = router['choice']
            assert actor in ('native', 'retrieval') and actor == row.get('route', row.get('actor'))
            if actor == 'native':
                assert native['success'] == router['success'] and native['steps'] == router['steps']
                assert native['assets']['actions.npy'] == router['assets']['actions.npy']
            signature = native['first']
            assert starts.setdefault(cid, (signature, actor)) == (signature, actor)
            lookup[cid, order] = dict(order=order, case=cid, task=row['task'], category=row['category'],
                                      native=row['native'], router=row['router'], actor=actor,
                                      physics=signature['post_warmup_simulator_state_sha256'])
        assert len(starts) == len(cases) and len(lookup) == 3 * len(starts)
        expected = set(DISPLAY) - {'Shared OOD'}
        if name == 'B':
            expected.add('Language Instructions')
        assert Counter((r['order'], r['task'], r['category']) for r in lookup.values()) == {
            (order, task, category): 2 for order in ORDERS for task in range(10) for category in expected
        }
        panels[name] = list(lookup.values())
    first_ids = {r['case'] for r in panels['A']}
    second_ids = {r['case'] for r in panels['B']}
    first_states = {r['physics'] for r in panels['A']}
    second_states = {r['physics'] for r in panels['B']}
    assert len(first_ids) == 140 and len(second_ids) == 160 and first_ids.isdisjoint(second_ids)
    assert len(first_states) == len(second_states) == 60 and first_states.isdisjoint(second_states)
    assert len(receipts) == 1800
    return panels, receipts, checkpoints


def task_means(rows, metric):
    assert {r['task'] for r in rows} == set(range(10))
    return np.array([np.mean([metric(r) for r in rows if r['task'] == task]) for task in range(10)])


def describe(rows, draws):
    outcome = lambda r: r['router'] - r['native']
    means = task_means(rows, outcome)
    selected = [r for r in rows if r['actor'] == 'retrieval']
    return dict(cases=len({r['case'] for r in rows}), starts=len({r['physics'] for r in rows}), scores=len(rows),
                native=sum(r['native'] for r in rows), router=sum(r['router'] for r in rows),
                delta_pp=100 * float(means.mean()),
                descriptive_interval_pp=np.quantile(100*means[draws].mean(axis=1), [.025, .975]).tolist(),
                wins=sum(outcome(r) > 0 for r in rows), losses=sum(outcome(r) < 0 for r in rows),
                routed_to_retrieval=len({r['case'] for r in selected}),
                order_delta_pp={order: 100*float(np.mean([outcome(r) for r in rows if r['order'] == order]))
                                for order in ORDERS})


def groups(rows):
    return {k: [r for r in rows if r['category'] == k or (k == 'Shared OOD' and r['category'] in CATEGORIES)]
            for k in DISPLAY}


def plot(metrics):
    names = list(DISPLAY)
    fig, ax = plt.subplots(figsize=(7.2, 4.3), layout='constrained')
    yy = np.arange(len(names))
    for panel, offset, color in (('A', -.13, '#315884'), ('B', .13, '#b15624')):
        delta = np.array([metrics[panel][k]['delta_pp'] for k in names])
        intervals = np.array([metrics[panel][k]['descriptive_interval_pp'] for k in names])
        ax.errorbar(delta, yy + offset, xerr=np.maximum(0, np.stack((delta-intervals[:, 0], intervals[:, 1]-delta))),
                    color=color, fmt='o', markersize=4, capsize=3, label=f'Panel {panel}')
    ax.axvline(0, color='#9a9ca2', linewidth=1)
    ax.set(yticks=yy, yticklabels=[DISPLAY[k] for k in names], xlabel='Paired success-rate change (percentage points)')
    ax.invert_yaxis()
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', alpha=.22)
    ax.legend(frameon=False, loc='lower right')
    for suffix in ('pdf', 'png'):
        fig.savefig(OUTPUT / f'cross_panel_effects.{suffix}', dpi=180)
    plt.close(fig)


def main():
    assert not OUTPUT.exists()
    panels, sources, checkpoints = normalize()
    draws = np.random.default_rng(61204).integers(10, size=(20_000, 10))
    summaries, offsets = {}, {}
    for name, rows in panels.items():
        summaries[name] = {key: describe(values, draws) for key, values in groups(rows).items()}
        common = groups(rows)
        clean_rate = task_means(common['Clean'], lambda r: r['router'])
        ood_rate = task_means(common['Shared OOD'], lambda r: r['router'])
        offsets[name] = dict(delta_pp=100*float((clean_rate-ood_rate).mean()),
                             descriptive_interval_pp=np.quantile(100*(clean_rate-ood_rate)[draws].mean(axis=1),
                                                                 [.025, .975]).tolist())
    difference = {}
    for category in DISPLAY:
        means = {name: task_means(groups(rows)[category], lambda r: r['router']-r['native'])
                 for name, rows in panels.items()}
        d = means['B'] - means['A']
        difference[category] = dict(delta_pp=100*float(d.mean()),
                                    descriptive_interval_pp=np.quantile(100*d[draws].mean(axis=1), [.025, .975]).tolist())
    assert [(summaries[p]['Shared OOD']['native'], summaries[p]['Shared OOD']['router']) for p in ('A','B')] == [
        (230, 264), (225, 304)]
    OUTPUT.mkdir()
    for p in (FIRST_REPORT, FIRST_LOCK, SECOND_REPORT, SECOND_CSV, SECOND_LOCK, PARENT_LOCK, Path(__file__)):
        sources[str(p)] = sha(p)
    write(OUTPUT / 'verified.json', dict(sources=sources, checkpoints=checkpoints, panels=summaries,
                                         router_clean_to_shared_ood_gap=offsets, between_panel_difference=difference,
                                         task_bootstrap_draws=20_000, physical_starts_per_panel=60,
                                         shared_physical_starts=0, plus_training_inputs=0,
                                         new_policy_updates=0, new_policy_rollouts=0))
    with (OUTPUT / 'paired_cases.csv').open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['panel', *panels['A'][0]])
        writer.writeheader()
        for name, rows in panels.items():
            writer.writerows(dict(row, panel=name) for row in rows)
    plot(summaries)
    print('Verified 1,800 archived records on two disjoint 60-state panels', flush=True)
    for name, result in summaries.items():
        print(name, result['Shared OOD'], offsets[name], flush=True)


if __name__ == '__main__':
    main()
