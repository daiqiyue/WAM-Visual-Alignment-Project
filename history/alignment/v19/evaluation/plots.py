"""Static scientific figures from all audited cases; percentages only on bars."""
from pathlib import Path
import numpy as np

ORDER = ['v16_memory', 'v18_memory_theia', 'v19_memory_theia_tenth']
LABELS = ['Memory', '+ Theia (1.74)', '+ Theia (0.174)']
GROUPS = ['Clean', 'OOD', 'Light', 'Background', 'Sensor']


def plot(directory, rates, rows, cases, category_map):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, groups in zip(axes, [['Clean', 'OOD'], ['Light', 'Background', 'Sensor']]):
        x = np.arange(len(groups))
        for index, (setting, label, color) in enumerate(zip(ORDER, LABELS, ['#df9c39', '#ae6aa5', '#4b8d9a'])):
            values = [100 * next(r['rate'] for r in rates if r['setting'] == setting and r['group'] == group) for group in groups]
            bars = axis.bar(x + (index - 1) * .25, values, .25, label=label, color=color)
            axis.bar_label(bars, labels=[f'{v:.1f}%' for v in values], padding=3, fontsize=8)
        axis.set_xticks(x, groups)
        axis.set_ylim(0, 113)
        axis.set_yticks([0, 25, 50, 75, 100])
        axis.set_ylabel('Success rate (%)')
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', alpha=.15)
        axis.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False)
    fig.text(.5, .01, 'Seed 0, fixed 5,000 updates; exposed development subset. Clean 10 / OOD 30 cases, 10 per category.', ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .05, 1, .89])
    for extension in ['png', 'pdf']:
        fig.savefig(directory / f'success_rates.{extension}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    inverse = {v: k for k, v in category_map.items()}
    ordered = sorted(cases, key=lambda c: (c['task_index'], GROUPS.index(inverse[c['category']])))
    lookup = {(r['setting'], r['case_id']): r['success'] for r in rows}
    data = np.array([[int(lookup[setting, case['case_id']]) for setting in ORDER] for case in ordered])
    assert data.shape == (40, 3)
    fig, axis = plt.subplots(figsize=(8, 14))
    axis.imshow(data, aspect='auto', cmap=ListedColormap(['#cc7777', '#5d9d7b']), vmin=0, vmax=1)
    axis.set_xticks(range(3), LABELS)
    axis.xaxis.tick_top()
    axis.set_yticks(range(40), [f'T{c["task_index"]:02d} {inverse[c["category"]]:<10} {c["case_id"]}' for c in ordered], fontsize=8)
    for y in range(40):
        for x in range(3):
            axis.text(x, y, 'S' if data[y, x] else 'F', ha='center', va='center', color='white', fontsize=8)
    axis.set_title('All paired cases; S = success, F = failure', pad=30, fontsize=11)
    fig.tight_layout()
    for extension in ['png', 'pdf']:
        fig.savefig(directory / f'all_case_outcomes.{extension}', dpi=180, bbox_inches='tight')
    plt.close(fig)
