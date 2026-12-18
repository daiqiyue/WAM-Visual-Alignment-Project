"""Plot admitted descriptive success counts without rescaling references."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parents[1]
source = BASE / 'evaluation/evidence/summary.json'
data = json.loads(source.read_text())
assert data['new_valid_trials'] == 80 and data['reused_valid_trials'] == 80
assert data['valid_infrastructure_errors'] == 0
out = BASE / 'analysis/evidence/completed_control_plot'
out.mkdir()
order = ['old_aug', 'old_memory', 'full_aug', 'full_memory']
fig, ax = plt.subplots(figsize=(8.2, 4.7))
x = np.arange(4)
for offset, group, color in [(-.18, 'Clean', '#4C78A8'), (.18, 'OOD', '#F28E2B')]:
    values = [next(r for r in data['summary'] if r['setting'] == s and r['group'] == group) for s in order]
    bars = ax.bar(x + offset, [100 * r['rate'] for r in values], width=.34, label=group, color=color)
    for bar, row in zip(bars, values):
        pct = 100 * row['rate']
        ax.text(bar.get_x() + bar.get_width()/2, pct + 1.5, f'{pct:.1f}%' if pct % 1 else f'{pct:.0f}%',
                ha='center', va='bottom', fontsize=10)
ax.set_xticks(x, ['LoRA\nAug', 'LoRA\nMemory', 'Full action\nAug', 'Full action\nMemory'])
ax.set_ylim(0, 113)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_ylabel('Success rate (%)')
ax.set_title('Full action adaptation: completed 5,000-step development results', fontsize=12)
ax.spines[['top', 'right']].set_visible(False)
ax.set_axisbelow(True)
ax.grid(axis='y', alpha=.2)
ax.legend(loc='lower left', frameon=False)
fig.text(.5, .015, 'One training seed; shared 10 clean + 30 OOD cases. Exposed development, not full LIBERO-Plus.',
         ha='center', fontsize=8.5)
fig.tight_layout(rect=(0, .05, 1, 1))
files = []
for ext in ['png', 'pdf']:
    path = out / ('success_rates.' + ext)
    fig.savefig(path, dpi=180, bbox_inches='tight')
    files.append({'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
plt.close(fig)
with (out / 'manifest.json').open('x') as f:
    json.dump({'state': 'generated_AI_view_pending', 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
               'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'AI_views': 0, 'human_reviews': 0, 'figures': files,
               'counts_rescaled': False, 'formal_or_reserved': False}, f, indent=2)
print({'figures': files, 'AI_views': 0})
