"""Simple English standalone figures; all cases retained."""
from pathlib import Path
import numpy as np
from .common import ORDER, LABELS, GROUPS


def plot(directory, rates, rows, cases, display):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    colors = ['#94a7b5', '#447e9d', '#d9ad6c', '#a35c36']
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7))
    for axis, groups in zip(axes, [GROUPS[:2], GROUPS[2:]]):
        x = np.arange(len(groups))
        width = .19
        for i, (setting, label, color) in enumerate(zip(ORDER, LABELS, colors)):
            values = [100 * next(r['rate'] for r in rates if r['setting'] == setting and r['group'] == g)
                      for g in groups]
            bars = axis.bar(x + (i - 1.5) * width, values, width, color=color, label=label)
            for bar, value in zip(bars, values):
                axis.text(bar.get_x() + bar.get_width() / 2, value + 1.5,
                          f'{value:.1f}', ha='center', fontsize=8)
        axis.set_xticks(x, groups)
        axis.set_ylim(0, 112)
        axis.set_ylabel('Success rate (%)')
        axis.spines[['top', 'right']].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis='y', alpha=.15)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2, frameon=False)
    fig.text(.5, .01, 'Seed0, fixed5,000 updates; exposed development subset. Clean10 / OOD30 per setting.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=[0, .04, 1, .85])
    for ext in ['png', 'pdf']:
        fig.savefig(directory / f'success_rates.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    matrix = np.array([[int(next(r['success'] for r in rows
                           if r['setting'] == setting and r['case_id'] == case['case_id']))
                        for setting in ORDER] for case in cases])
    fig, axis = plt.subplots(figsize=(11, 15))
    axis.imshow(matrix, aspect='auto', cmap=ListedColormap(['#ca7777', '#609c80']), vmin=0, vmax=1)
    axis.set_xticks(range(4), ['Old augmentation', 'Old + Memory', 'New augmentation', 'New + Memory'])
    axis.xaxis.tick_top()
    inverse = {v: k for k, v in display.items()}
    names = []
    for i, case in enumerate(cases):
        names.append(f'T{case["task_index"]:02d} {inverse[case["category"]]}   {case["case_id"]}')
        for j in range(4):
            axis.text(j, i, 'S' if matrix[i, j] else 'F', ha='center', va='center', color='white', fontsize=8)
    axis.set_yticks(range(40), names, fontsize=8)
    axis.set_title('All paired cases: S = success, F = failure', pad=22)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(directory / f'all_case_outcomes.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)
