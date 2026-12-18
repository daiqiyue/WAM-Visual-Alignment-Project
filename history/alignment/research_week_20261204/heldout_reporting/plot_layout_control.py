"""Render the absolute closed-loop scores in the verified layout control."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


OUT = Path(__file__).resolve().parent / 'mean_layout_control_results'


def main():
    data = json.loads((OUT / 'verified.json').read_text())
    groups = data['groups']
    settings = [('native', 'Native v184', '#73869B'),
                ('mean', 'Clean task-mean layout', '#B47845'),
                ('image', 'Current image layout', '#1C766E')]
    panels = [('Clean', 'Clean'), ('OOD six', 'Visual and physical OOD'), ('OOD seven', 'All seven OOD categories')]
    fig, ax = plt.subplots(figsize=(8.8, 4.65))
    fig.patch.set_facecolor('white')
    positions = np.arange(len(panels))
    width = 0.225
    for index, (arm, label, color) in enumerate(settings):
        results = [(groups[key][arm], groups[key]['n']) for key, _ in panels]
        bars = ax.bar(positions + (index - 1) * width, [100 * y / n for y, n in results],
                      width=width * 0.91, label=label, color=color, zorder=3)
        ax.bar_label(bars, [f'{y}/{n}' for y, n in results], padding=4, fontsize=10, color='#243042')
    ax.set_xticks(positions, [name for _, name in panels], fontsize=10.3)
    ax.set_ylim(0, 107)
    ax.set_yticks(np.arange(0, 101, 25))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.set_ylabel('Task success rate', color='#243042', fontsize=11)
    ax.grid(axis='y', color='#DCE2E6', linewidth=0.65, zorder=0)
    ax.tick_params(axis='both', length=0, pad=7, labelcolor='#3E4B57')
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(0.093, 0.938, 'Current image layout improves closed-loop OOD success',
             fontsize=17, weight='bold', color='#172331')
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncol=3, loc='upper left',
               bbox_to_anchor=(0.093, 0.899), borderaxespad=0, fontsize=10.5)
    delta = groups['OOD seven']['image_minus_mean_points']
    lo, hi = groups['OOD seven']['task_cluster_interval']
    fig.text(0.093, 0.075,
             f'All OOD, image vs. mean   +{delta:.1f} pp   (task-cluster 95% interval +{lo:.1f} to +{hi:.1f} pp)',
             fontsize=10, color='#243042')
    fig.text(0.093, 0.038, 'One checkpoint. Previously scored LIBERO-Plus Long panel. Matched control and starts.',
             fontsize=9, color='#5B6876')
    fig.subplots_adjust(left=0.095, right=0.987, top=0.80, bottom=0.195)
    fig.savefig(OUT / 'layout_control.pdf')
    fig.savefig(OUT / 'layout_control.png', dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    main()
