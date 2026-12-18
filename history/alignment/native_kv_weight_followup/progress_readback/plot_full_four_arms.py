"""Plot only the complete, already audited four-arm development comparison."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'fixed_prefix_OOD120_20261124T144800Z/summary.json'
OUT = SOURCE.parent
d = json.loads(SOURCE.read_text())
assert d['through_shard'] == 6 and d['completed_new_rollouts'] == 140
assert d['verified_OOD_rollouts'] == 120 and d['remaining_OOD_rollouts'] == 0
groups = ['Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise', 'OOD']
labels = ['Clean', 'Lighting', 'Background', 'Sensor', 'OOD overall']
arms = [
    ('common_10k', 'Common start (10k)', '#355C7D'),
    ('matched_native', 'No added K/V loss (15k)', '#9C9C9C'),
    ('weight_001', 'K/V loss 0.001 (15k)', '#43A09B'),
    ('weight_01', 'K/V loss 0.01 (15k)', '#D89047'),
]
for group, expected in zip(groups, [20, 40, 40, 40, 120]):
    assert all(d['counts'][group][arm]['cases'] == expected for arm, _, _ in arms)
for suffix in ['png', 'svg']:
    assert not (OUT / ('four_arm_success_rates.' + suffix)).exists()
fig, ax = plt.subplots(figsize=(10.5, 4.7))
x = np.arange(len(groups))
for j, (arm, label, color) in enumerate(arms):
    values = [100 * d['counts'][group][arm]['successes'] / d['counts'][group][arm]['cases']
              for group in groups]
    bars = ax.bar(x + (j-1.5)*.20, values, width=.19, color=color, label=label)
    ax.bar_label(bars, labels=[f'{v:.1f}' for v in values], fontsize=8, padding=2)
ax.set(xticks=x, xticklabels=labels, ylim=(0, 108), ylabel='Success rate (%)',
       title='Native 784-token interface: fixed development results')
ax.set_yticks([0, 25, 50, 75, 100])
ax.spines[['top', 'right']].set_visible(False)
ax.set_axisbelow(True)
ax.grid(axis='y', color='#E8E8E8', linewidth=.6)
ax.legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(.5, -.12), fontsize=9)
fig.text(.5, .01, 'One training seed; exposed LIBERO-Plus development subset; control rollouts reused.',
         ha='center', fontsize=8, color='#555555')
fig.tight_layout(rect=(0, .07, 1, 1))
for suffix in ['png', 'svg']:
    fig.savefig(OUT / ('four_arm_success_rates.' + suffix), dpi=180, bbox_inches='tight')
plt.close(fig)
metadata = dict(summary=str(SOURCE), summary_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                percentage_labels_only=True, four_arm_counts=d['counts'],
                policy_or_GPU_calls=0, new_rollouts=0, new_training_updates=0)
(OUT / 'four_arm_plot_sources.json').write_text(json.dumps(metadata, indent=2) + '\n')
print(OUT / 'four_arm_success_rates.png')
