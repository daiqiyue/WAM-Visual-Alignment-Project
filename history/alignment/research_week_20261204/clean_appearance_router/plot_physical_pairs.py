"""Plot clean-to-OOD transfer and first-command sensitivity at matched resets."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
POLICIES = (('native', 'Native v184', '#536579'), ('retrieval', 'Fixed DINOv2 retrieval', '#8472a0'),
            ('router', 'Appearance router', '#117d77'))


def main():
    source = json.loads((HERE / 'independent_210_same_physics_readback.json').read_text())
    assert source['start_pairs'] == 180
    values = source['analysis']
    figure, (success, commands) = plt.subplots(1, 2, figsize=(10.4, 4.35), gridspec_kw={'width_ratios': (1, 1.3)})

    for i, (arm, label, color) in enumerate(POLICIES):
        group = values[arm]
        clean = group['clean_success_starts']
        retained = group['starts_successful_on_clean_and_all_six']
        percent = 100 * retained / clean
        success.barh(i, percent, height=.49, color=color, zorder=3)
        success.text(percent + 2.3, i, f'{retained}/{clean}', ha='left', va='center', color=color, fontsize=10)
    success.set_yticks(range(len(POLICIES)), [label for _, label, _ in POLICIES])
    success.invert_yaxis()
    success.set_xlim(0, 103)
    success.set_xticks(np.arange(0, 101, 20))
    success.set_xlabel('Share of clean successes (%)')
    success.set_title('Succeeds under all six variants', loc='left', fontweight='bold', pad=12)

    categories = ('Light Conditions', 'Background Textures', 'Sensor Noise')
    ranks = np.arange(len(categories))
    for i, (arm, label, color) in enumerate(POLICIES[:2]):
        rms = [values[arm]['groups'][cat]['median_initial_translation_rms'] for cat in categories]
        commands.scatter(rms, ranks + (i - .5) * .19, label=label, color=color, s=40, zorder=3)
    commands.set_xscale('log')
    commands.set_yticks(ranks, ('Lighting', 'Background texture', 'Sensor noise'))
    commands.invert_yaxis()
    commands.set_xlim(1e-6, .3)
    commands.set_xlabel('Median translation change in first 8 commands (RMS)')
    commands.set_title('Initial action sensitivity', loc='left', fontweight='bold', pad=12)
    commands.legend(loc='lower center', bbox_to_anchor=(.5, 1.14), frameon=False, ncols=2, fontsize=8.5)

    for axis in (success, commands):
        axis.spines[['top', 'right', 'left']].set_visible(False)
        axis.spines['bottom'].set_color('#c3cbd3')
        axis.tick_params(length=0)
        axis.set_axisbelow(True)
        axis.grid(axis='x', color='#e7eaed')
    figure.subplots_adjust(left=.18, right=.981, top=.79, bottom=.25, wspace=.63)
    figure.text(.18, .075, '30 clean starts, six variants across three visual perturbation types, one policy checkpoint.',
                color='#46535f', fontsize=9)
    for suffix in ('png', 'pdf'):
        figure.savefig(HERE / f'independent_210_physical_pairs.{suffix}', dpi=200, facecolor='white')
    plt.close(figure)


if __name__ == '__main__':
    main()
