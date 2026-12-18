"""Render the completed 320-case Long panel and the matched order-zero replication."""

import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write


HERE = Path(__file__).resolve().parent
HISTORY = HERE.parent / 'heldout_reporting'
TRIAL = HISTORY / 'broad_closed_loop_results'
OLDER = HISTORY / 'order_replication_results'
OUTPUT = HERE / 'broad_panel_evidence'
ARMS = ('native', 'router')
SUMMARY = ('Clean', 'OOD all seven', 'OOD visual and physical')
DISPLAY = {'Clean': 'Clean', 'Background Textures': 'Background texture', 'Camera Viewpoints': 'Camera viewpoint',
           'Language Instructions': 'Language instructions', 'Light Conditions': 'Lighting',
           'Objects Layout': 'Object layout', 'Robot Initial States': 'Robot initial state', 'Sensor Noise': 'Sensor noise',
           'OOD all seven': 'OOD · seven categories', 'OOD visual and physical': 'OOD · visual and physical'}


def case_rows(table):
    with table.open(newline='') as handle:
        return [dict(r, task=int(r['task']), **{a: int(r[a]) for a in ARMS}) for r in csv.DictReader(handle)]


def belongs(row, group):
    if group == 'OOD all seven':
        return row['category'] != 'Clean'
    if group == 'OOD visual and physical':
        return row['category'] not in ('Clean', 'Language Instructions')
    return row['category'] == group


def per_task(rows, group):
    result = []
    for task in range(10):
        group_rows = [r['router'] - r['native'] for r in rows if r['task'] == task and belongs(r, group)]
        assert group_rows
        result.append(np.mean(group_rows))
    return np.asarray(result)


def validate(proof, latest):
    assert proof['paired_cases'] == len(latest) == 320 and len({r['case'] for r in latest}) == 320
    assert proof['scored_rollouts'] == 640 and proof['plus_training_inputs'] == 0
    assert proof['distinct_raw_initial_states'] == len({r['raw_state'] for r in latest}) == 80
    assert Counter((r['task'], r['category']) for r in latest) == {
        (task, k): 4 for task in range(10) for k in DISPLAY if k not in SUMMARY[1:]
    }
    for name in DISPLAY:
        rows = [r for r in latest if belongs(r, name)]
        result = proof['result'][name]
        assert result['n'] == len(rows)
        assert result['successes'] == {a: sum(r[a] for r in rows) for a in ARMS}
        assert result['paired_wins'] == sum(r['router'] > r['native'] for r in rows)
        assert result['paired_losses'] == sum(r['router'] < r['native'] for r in rows)
        assert np.isclose(result['delta_points'], 100 * per_task(latest, name).mean())


def figure(metrics):
    blocks = list(DISPLAY)
    y = np.arange(len(blocks))
    fig, ax = plt.subplots(figsize=(7.3, 5.2), layout='constrained')
    for arm, offset, label, color in (('native', -.17, 'Native v184', '#60697a'),
                                      ('router', .17, 'Scene-aligned router', '#227c79')):
        values = [100*metrics[k]['successes'][arm]/metrics[k]['n'] for k in blocks]
        bars = ax.barh(y + offset, values, height=.29, color=color, label=label)
        ax.bar_label(bars, labels=[f'{v:.1f}' for v in values], padding=3, fontsize=7)
    ax.set(yticks=y, yticklabels=list(DISPLAY.values()), xlabel='Task success rate (%)', xlim=(0, 110))
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=.22)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.legend(frameon=False, bbox_to_anchor=(1, 1.11), loc='upper right', ncols=2)
    for suffix in ('pdf', 'png'):
        fig.savefig(OUTPUT / f'official_long_320.{suffix}', dpi=180)
    plt.close(fig)


def run():
    new_proof, old_proof = read(TRIAL / 'verified.json'), read(OLDER / 'verified.json')
    lock_path = HISTORY / 'broad_closed_loop_lock.json'
    lock = read(lock_path)
    parent = HISTORY / 'confirmation_policy_lock.json'
    assert new_proof['lock'] == sha(lock_path) and old_proof['parent'] == sha(parent)
    assert read(parent)['checkpoint']['digest'] == new_proof['checkpoint'] == lock['checkpoint']['digest']
    assert sha(TRIAL / 'paired.csv') == new_proof['csv_sha256'] and sha(OLDER / 'paired.csv') == old_proof['csv_sha256']
    older = [r for r in case_rows(OLDER / 'paired.csv') if r['order'] == '0']
    latest = case_rows(TRIAL / 'paired.csv')
    assert len(older) == 160 and {r['case'] for r in latest}.isdisjoint(r['case'] for r in older)
    validate(new_proof, latest)
    rng = np.random.default_rng(61204)
    resampled_tasks = rng.integers(10, size=(20_000, 10))
    compare = {}
    for group in DISPLAY:
        old, new = per_task(older, group), per_task(latest, group)
        delta = 100 * (new - old)
        compare[group] = dict(old_order_zero_delta_pp=100*float(old.mean()), new_order_zero_delta_pp=100*float(new.mean()),
                              difference_pp=float(delta.mean()),
                              descriptive_task_interval_pp=np.quantile(delta[resampled_tasks].mean(axis=1), [.025, .975]).tolist())

    OUTPUT.mkdir()
    inputs = (TRIAL/'verified.json', TRIAL/'paired.csv', lock_path, OLDER/'verified.json', OLDER/'paired.csv', parent)
    write(OUTPUT / 'verified.json', dict(sources={str(p): sha(p) for p in inputs},
                                         scores=new_proof['result'], gaps=new_proof['gaps'], same_order_comparison=compare))
    metrics = new_proof['result']
    lines = ['# Independent 320-case official Long comparison', '',
             'Two frozen policies executed all 640 trajectories under the same lock. The 320 cases cover 80 distinct '
             'raw physics states. Each task contributes four cases per category. Results apply to the evaluated Long subset.', '',
             '| Condition | Native v184 | Scene-aligned router | Paired change | 95% descriptive interval |',
             '| --- | ---: | ---: | ---: | ---: |']
    for k in DISPLAY:
        m = metrics[k]
        low, high = m['task_cluster_interval']
        cells = [f"{m['successes'][a]}/{m['n']} ({100*m['successes'][a]/m['n']:.1f}%)" for a in ARMS]
        lines.append(f"| {DISPLAY[k]} | {' | '.join(cells)} | {m['delta_points']:+.1f} pp | {low:+.1f} to {high:+.1f} pp |")
    lines.extend(['', '## Robustness targets', ''])
    for k in SUMMARY[1:]:
        g = new_proof['gaps'][k]
        lower, upper = g['router']['task_cluster_interval']
        m = metrics[k]
        target = g['practical_targets']
        comparison = compare[k]
        lines.append(f"- {DISPLAY[k]} had {m['paired_wins']} paired gains and {m['paired_losses']} losses. "
                     f"The router's clean–OOD gap was {g['router']['gap_points']:.1f} pp "
                     f"({lower:+.1f} to {upper:+.1f} pp). The three preset point-estimate targets passed for "
                     f"{sum(target.values())}/3 criteria. With the same weights on the earlier panel, "
                     f"the paired OOD gain was {comparison['old_order_zero_delta_pp']:+.1f} pp.")
    lines.extend(['', '[Full conditions and task-level contrasts](verified.json) · [Success-rate figure](official_long_320.pdf)'])
    (OUTPUT / 'findings.md').write_text('\n'.join(lines) + '\n')
    figure(metrics)
    print('Validated and rendered complete 320-case comparison', {k: metrics[k]['successes'] for k in SUMMARY}, flush=True)


if __name__ == '__main__':
    run()
