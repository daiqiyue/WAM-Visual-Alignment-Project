"""Render the completed independent-initialization scores and remaining failures."""

from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
NAMES = ('Clean', 'OOD', 'Light Conditions', 'Background Textures', 'Sensor Noise')
LABELS = ('Clean', 'OOD', 'Lighting', 'Background\ntexture', 'Sensor\nnoise')
POLICIES = (('native', 'Native v184', '#566473'), ('retrieval', 'Fixed DINOv2 retrieval', '#a6b3bf'),
            ('router', 'Appearance router', '#117d77'))


def main():
    result = json.loads((HERE / 'fresh_panel_results/analysis.json').read_text())
    remaining = json.loads((HERE / 'fresh_actor_headroom.json').read_text())
    assert result['coverage']['paired_cases'] == 210 and remaining['source'] == result['case_table']
    groups = result['groups']
    headroom = remaining['counts']
    assert all(groups[name]['router'] == headroom[name]['router'] for name in NAMES)

    diagram, (scores, failures) = plt.subplots(1, 2, figsize=(11.5, 4.7),
        gridspec_kw={'width_ratios': (1.75, 1)})
    ticks = np.arange(len(NAMES))
    width = 0.25
    for i, (key, label, color) in enumerate(POLICIES):
        rates = [groups[name][key] / groups[name]['n'] * 100 for name in NAMES]
        scores.bar(ticks + (i - 1) * width, rates, width * .94, color=color, label=label, zorder=3)
    for i, name in enumerate(NAMES):
        value = groups[name]['router'] / groups[name]['n'] * 100
        scores.text(i + width, value + 2.2, f'{value:.1f}', fontsize=9,
                    color='#095b55', fontweight='bold', ha='center')
    scores.set_title('Matched closed-loop success', loc='left', fontweight='bold', pad=12)
    scores.set_xticks(ticks, LABELS)
    scores.set_ylabel('Success rate (%)')
    scores.set_ylim(0, 106)
    scores.set_yticks(np.arange(0, 101, 20))
    scores.legend(loc='lower center', bbox_to_anchor=(.5, 1.095), ncols=3, frameon=False, fontsize=9)

    y = np.arange(3)
    visible = NAMES[2:]
    both_failed = [headroom[k]['both_failed'] for k in visible]
    select_miss = [len(headroom[k]['route_misses']) for k in visible]
    failures.barh(y, both_failed, color='#586a79', height=.58, label='Both actors failed', zorder=3)
    failures.barh(y, select_miss, left=both_failed, color='#d6aa47', height=.58,
                  label='Other actor succeeded', zorder=3)
    for j, (a, b) in enumerate(zip(both_failed, select_miss, strict=True)):
        failures.text(a / 2, j, str(a), ha='center', va='center', color='white', fontsize=10)
        failures.text(a + b / 2, j, str(b), ha='center', va='center', color='#2b210c', fontsize=10)
    failures.set_title('Remaining OOD failures', loc='left', fontweight='bold', pad=12)
    failures.set_yticks(y, ('Lighting', 'Background', 'Sensor noise'))
    failures.invert_yaxis()
    failures.set_xlim(0, 16)
    failures.set_xticks((0, 5, 10, 15))
    failures.set_xlabel('Failed router episodes')
    failures.legend(loc='lower center', bbox_to_anchor=(.5, 1.095), ncols=2, frameon=False, fontsize=9)
    for axis in (scores, failures):
        for side in ('top', 'right'):
            axis.spines[side].set_visible(False)
        axis.spines[['left', 'bottom']].set_color('#c2cad1')
        axis.tick_params(length=0, color='#c2cad1')
        axis.set_axisbelow(True)
    scores.grid(axis='y', color='#e8ebee', zorder=0)
    failures.grid(axis='x', color='#e8ebee', zorder=0)
    diagram.subplots_adjust(left=.075, right=.982, top=.83, bottom=.21, wspace=.39)
    diagram.text(.075, .045, '210 matched starts across 10 tasks. The 180 OOD starts use perturbation variants seen in development.',
                 color='#46535f', fontsize=9)
    diagram.savefig(HERE / 'independent_210_success_and_headroom.png', dpi=200, facecolor='white')
    diagram.savefig(HERE / 'independent_210_success_and_headroom.pdf', facecolor='white')
    plt.close(diagram)


if __name__ == '__main__':
    main()
