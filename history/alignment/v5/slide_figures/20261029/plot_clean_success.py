"""Plot locked v3 clean evaluation results without new rollouts."""
from pathlib import Path
import csv
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/path/to/Conv_AI')
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / 'formal_by_seed_v3.csv'

def main():
    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    with SOURCE.open(newline='') as stream:
        records = list(csv.DictReader(stream))
    data = []
    for method, label, color in [
        ('C0_reference', 'DiT4DiT / C0', '#486A9B'),
        ('svam_cosmos', 'S-VAM', '#159A8C'),
        ('agra_cosmos', 'AGRA', '#D78B39'),
    ]:
        rows = [r for r in records if r['method'] == method]
        assert len(rows) == (1 if method == 'C0_reference' else 3), method
        successes = sum(int(r['clean_new_successes']) for r in rows)
        trials = sum(int(r['clean_new_episodes']) for r in rows)
        data.append(dict(method=method, label=label, color=color,
                         successes=successes, rollouts=trials,
                         policies=len(rows), success_percent=100 * successes / trials))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(8, 5.5), facecolor='white')
    bars = ax.bar([r['label'] for r in data], [r['success_percent'] for r in data],
                  color=[r['color'] for r in data], width=.53, zorder=3)
    for bar, row in zip(bars, data):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+1.7,
                f"{row['success_percent']:.1f}%", ha='center', va='bottom', fontsize=16)
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel('Success rate (%)')
    ax.set_title('Clean LIBERO-10 Success Rate', fontsize=20, pad=20)
    ax.grid(axis='y', color='#E5E8EC', linewidth=.8, zorder=0)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color('#C6CDD4')
    ax.tick_params(axis='both', length=0, pad=10)
    fig.text(.12, .045, '50 clean cases per policy. C0: one policy; S-VAM / AGRA: three seeds.',
             fontsize=9, color='#596573')
    fig.subplots_adjust(left=.12, right=.98, bottom=.17, top=.85)
    stem = 'svam_agra_vs_c0_clean_simple_en_percent'
    for ext in ['png', 'svg', 'pdf']:
        fig.savefig(OUT / f'{stem}.{ext}', dpi=220, facecolor='white')
    plt.close(fig)
    with (OUT / f'{stem}_source.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == source_hash
    (OUT / f'{stem}_provenance.json').write_text(json.dumps({
        'source': str(SOURCE), 'sha256': source_hash, 'new_rollouts': 0,
        'subset': 'clean_new: 50 fixed clean cases per policy, separate from paired clean',
        'aggregation': 'pooled successes / trials; equal case counts per seed',
        'fraction_labels_shown': False, 'original_results_unchanged': True,
    }, indent=2) + '\n')
    print(json.dumps(data, indent=2))

if __name__ == '__main__':
    main()
