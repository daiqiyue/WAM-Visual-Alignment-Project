"""Plot complete six-condition scores and paired failures after evidence verification."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .paired_routing_analysis import analyze, read_complete


HERE = Path(__file__).resolve().parent
CATEGORIES = ('Light Conditions', 'Background Textures', 'Camera Viewpoints', 'Objects Layout',
              'Robot Initial States', 'Sensor Noise')
LABELS = ('Lighting', 'Background texture', 'Camera viewpoint', 'Object layout', 'Robot initial state', 'Sensor noise')
POLICIES = (('native', 'Native v184', '#566473', 's'), ('retrieval', 'Fixed DINOv2 retrieval', '#8472a0', '^'),
            ('success', 'Appearance router', '#117d77', 'o'))


def draw(groups, coverage):
    diagram, (score_axis, fail_axis) = plt.subplots(1, 2, figsize=(11.2, 5.3),
                                                   gridspec_kw={'width_ratios': (1.6, 1)})
    categories = ('Clean', 'OOD', *CATEGORIES)
    positions = np.arange(len(categories))
    for i, (arm, label, color, marker) in enumerate(POLICIES):
        rates = [100 * groups[name][arm] / groups[name]['n'] for name in categories]
        score_axis.scatter(rates, positions + (i - 1) * .22, s=34, label=label, color=color, marker=marker, zorder=3)
    score_axis.set_yticks(positions, ('Clean', 'OOD average', *LABELS))
    score_axis.axhline(1.55, color='#e0e5e7', lw=.9)
    score_axis.invert_yaxis()
    score_axis.set_xlim(-3, 104)
    score_axis.set_xticks(np.arange(0, 101, 20))
    score_axis.set_xlabel('Task success (%)')
    score_axis.set_title('Same physical starts', loc='left', fontweight='bold', pad=13)
    score_axis.legend(loc='lower center', bbox_to_anchor=(.5, 1.12), frameon=False, ncols=3, fontsize=8)

    counts = np.arange(len(CATEGORIES))
    failed = [coverage[k]['both_fail'] for k in CATEGORIES]
    alternate = [len(coverage[k]['route_misses']) for k in CATEGORIES]
    fail_axis.barh(counts, failed, label='Both actors failed', color='#61768b', height=.56, zorder=3)
    fail_axis.barh(counts, alternate, left=failed, label='Other actor succeeded', color='#d3a84b', height=.56, zorder=3)
    for i, (a, b) in enumerate(zip(failed, alternate)):
        if a:
            fail_axis.text(a / 2, i, str(a), color='white', va='center', ha='center', fontsize=8)
        if b:
            fail_axis.text(a + b / 2, i, str(b), color='#29241d', va='center', ha='center', fontsize=8)
    fail_axis.set_yticks(counts, LABELS)
    fail_axis.invert_yaxis()
    fail_axis.set_xlim(0, max(5, 5 * ((max(a + b for a, b in zip(failed, alternate)) + 4) // 5)))
    fail_axis.set_xlabel('Router failures (out of 20 per perturbation)')
    fail_axis.set_title('Where the router still fails', loc='left', fontweight='bold', pad=13)
    fail_axis.legend(loc='lower center', bbox_to_anchor=(.5, 1.12), frameon=False, ncols=2, fontsize=8,
                     columnspacing=1.0, handlelength=1.5)

    for axis in (score_axis, fail_axis):
        axis.spines[['top', 'right', 'left']].set_visible(False)
        axis.spines['bottom'].set_color('#c2cad1')
        axis.tick_params(length=0)
        axis.set_axisbelow(True)
        axis.grid(axis='x', color='#e8ebee')
    diagram.subplots_adjust(left=.15, right=.982, top=.80, bottom=.22, wspace=.65)
    diagram.text(.15, .075, 'Official LIBERO-Plus Long subset · 20 clean starts · 120 OOD starts · One training instance',
                 color='#46535f', fontsize=9)
    return diagram


def main():
    results = HERE / 'expanded_results'
    rows, _ = read_complete(results)
    summary = json.loads((results / 'analysis.json').read_text())
    assert len(rows) == 140 and not summary['coverage']['missing']
    coverage = analyze(rows)['coverage']
    diagram = draw(summary['groups'], coverage)
    for suffix in ('png', 'pdf'):
        destination = HERE / f'official_140_success_and_headroom.{suffix}'
        temporary = destination.with_suffix(f'.{suffix}.part')
        with temporary.open('wb') as handle:
            diagram.savefig(handle, format=suffix, dpi=200, facecolor='white')
        temporary.replace(destination)
    plt.close(diagram)


if __name__ == '__main__':
    main()
