"""Plot hinge travel and object placement on matching official starts."""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main(folder):
    verification = json.loads((folder/'verified.json').read_text())
    traces = json.loads((folder/'traces.json').read_text())
    names = ('Clean', 'Lighting', 'Background texture', 'Sensor noise')
    fig, panels = plt.subplots(2, 2, figsize=(9.1, 5.9), sharex=True, sharey=True,
                               layout='constrained')
    for panel, row, name in zip(panels.flat, verification['rows'], names, strict=True):
        data = traces['benchmark'][row['case']]
        for key, label, color in (('scene', 'Scene retrieval', '#00767a'),
                                  ('native', 'Native v184', '#874a9c')):
            seq = np.asarray(data[key])
            step = np.arange(len(seq))
            panel.plot(step, seq[:, 2], color=color, label=label, lw=1.7)
            panel.fill_between(step, .00, .045, where=seq[:, 0].astype(bool), color=color,
                               alpha=.45, lw=0)
            touch = seq[:, 3].astype(bool)
            panel.scatter(step[touch], seq[touch, 2], s=10, c=color, marker='.', linewidths=0)
        panel.axvline(row['horizon'], color='#516068', lw=.8, ls='--')
        panel.set_title(name, loc='left', weight='bold')
        panel.set_ylim(-.015, 1.10)
        panel.spines[['top', 'right']].set_visible(False)
        panel.grid(axis='y', color='#d8dfe0', linewidth=.6)
    panels[0, 0].legend(loc='upper right', frameon=False, fontsize=9)
    fig.suptitle('Dots: robot–door contact   ·   Shading: mug inside   ·   Dashed line: donor ends', fontsize=10)
    fig.supylabel('Door opening (fraction of joint range)')
    fig.supxlabel('Environment step')
    fig.savefig(folder/'door_motion.png', dpi=190)
    fig.savefig(folder/'door_motion.pdf')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
