"""Simple static figures from all audited cases; no selected favorable examples."""
from pathlib import Path
import numpy as np

ORDER = ['native_official_aug', 'native_official_memory', 'native_theia_current', 'native_memory_theia_current']
LABELS = ['Augmentation only', '+ Memory', '+ Theia', '+ Memory + Theia']
COLORS = ['#4b6b8a', '#df9c39', '#48a48a', '#ae6aa5']
GROUPS = ['Clean', 'OOD', 'Light', 'Background', 'Sensor']


def plot_all(directory, rates, rows, cases, category_map):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
    def rate(mode, group): return next(r['rate'] * 100 for r in rates if r['model'] == mode and r['group'] == group)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, groups in zip(axes, [['Clean', 'OOD'], ['Light', 'Background', 'Sensor']]):
        x = np.arange(len(groups)); width = .19
        for index, (mode, label, color) in enumerate(zip(ORDER, LABELS, COLORS)):
            values = [rate(mode, group) for group in groups]
            bars = ax.bar(x + (index - 1.5) * width, values, width, label=label, color=color)
            ax.bar_label(bars, labels=[f'{v:.0f}%' for v in values], padding=3, fontsize=8)
        ax.set_xticks(x, groups); ax.set_ylim(0, 113); ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel('Success rate (%)'); ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels(); fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False)
    fig.text(.5, .01, 'Fixed 5,000 updates, seed 0; exposed development subset. Clean 10 / OOD 30 cases per model; 10 per perturbation category.', ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .05, 1, .89])
    for extension in ['png', 'pdf']: fig.savefig(directory / f'success_rates.{extension}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    lookup = {(r['model'], r['case_id']): r for r in rows}
    inverse = {v: k for k, v in category_map.items()}
    ordered = sorted(cases, key=lambda r: (r['task_index'], GROUPS.index(inverse[r['category']])))
    data = np.array([[int(lookup[m, r['case_id']]['success']) for m in ORDER] for r in ordered])
    assert data.shape == (40, 4)
    fig, ax = plt.subplots(figsize=(8, 14))
    ax.imshow(data, aspect='auto', cmap=ListedColormap(['#cc7777', '#5d9d7b']), vmin=0, vmax=1)
    ax.set_xticks(range(4), LABELS); ax.xaxis.tick_top(); ax.tick_params(axis='x', labelsize=9)
    ax.set_yticks(range(40), [f'T{r["task_index"]:02d}  {inverse[r["category"]]:<10}  {r["case_id"]}' for r in ordered], fontsize=8)
    for y in range(40):
        for x in range(4): ax.text(x, y, str(data[y, x]), ha='center', va='center', fontsize=9, color='white')
    for boundary in np.arange(3.5, 39, 4): ax.axhline(boundary, color='white', lw=1.5)
    ax.set_title('Every fixed development case: 1 = success, 0 = true step-limit failure', pad=30, fontsize=10)
    fig.tight_layout()
    for extension in ['png', 'pdf']: fig.savefig(directory / f'all_case_outcomes.{extension}', dpi=180, bbox_inches='tight')
    plt.close(fig)
