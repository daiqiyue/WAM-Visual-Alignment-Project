"""Plot source-verified success rates across the seven official Long categories."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


OUT = Path(__file__).resolve().parent / 'order_replication_results'
LABELS = [('Clean', 'Clean'), ('Background Textures', 'Background texture'),
          ('Camera Viewpoints', 'Camera viewpoint'), ('Light Conditions', 'Lighting'),
          ('Objects Layout', 'Object layout'), ('Robot Initial States', 'Robot initial state'),
          ('Sensor Noise', 'Sensor noise'), ('Language Instructions', 'Language instruction')]


def main():
    data = json.loads((OUT / 'verified.json').read_text())
    assert data['new_rollouts'] == 640 and data['paired_cases'] == 160
    groups = data['groups']['pooled']
    native = [100 * groups[key]['native'] / groups[key]['n'] for key, _ in LABELS]
    router = [100 * groups[key]['router'] / groups[key]['n'] for key, _ in LABELS]
    y = list(range(len(LABELS)))
    summary = groups['OOD seven']
    lo, hi = summary['task_cluster_interval']
    navy, teal, grey = '#435C77', '#15756F', '#B6C2CD'
    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    ax.grid(axis='x', color='#E5EBEF', linewidth=0.75, zorder=0)
    for index, original, routed in zip(y, native, router, strict=True):
        ax.plot([original, routed], [index, index], color=grey, linewidth=2.5, zorder=2)
    ax.scatter(native, y, label='Native v184', facecolor='white', edgecolor=navy, linewidth=1.4,
               s=59, clip_on=False, zorder=4)
    ax.scatter(router, y, label='Image-conditioned router', marker='D', color=teal,
               edgecolor='white', linewidth=0.45, s=39, clip_on=False, zorder=5)
    ax.set_yticks(y, [label for _, label in LABELS], fontsize=10.5)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.set_xlim(0, 102)
    ax.set_ylim(-0.65, 7.65)
    ax.invert_yaxis()
    ax.axhline(0.5, color='#BEC8D0', linewidth=0.7)
    ax.tick_params(axis='both', length=0, pad=7, labelcolor='#344352')
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel('Task success rate', fontsize=10.5, color='#344352')
    fig.text(0.07, 0.943, 'Image-conditioned routing improves OOD control',
             fontsize=17, weight='bold', color='#172331')
    fig.text(0.07, 0.884,
             f'Overall OOD   {summary["native"]}/{summary["n"]} → {summary["router"]}/{summary["n"]}'
             f'   (+{summary["delta_points"]:.1f} pp, task-cluster 95% interval +{lo:.1f} to +{hi:.1f} pp)',
             fontsize=10.3, color='#344352')
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncol=2, loc='upper left',
               bbox_to_anchor=(0.07, 0.85), borderaxespad=0, fontsize=10.3)
    fig.text(0.07, 0.043, 'Same 160 starts across three training orders. LIBERO-Plus Long subset.',
             fontsize=9.2, color='#536271')
    fig.subplots_adjust(left=0.245, right=0.96, top=0.765, bottom=0.19)
    fig.savefig(OUT / 'official_long_across_orders.pdf')
    fig.savefig(OUT / 'official_long_across_orders.png', dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    main()
