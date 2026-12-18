"""Readable labels for already-completed results; preserve the original report."""
import csv
import datetime
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    done = json.loads((HERE / 'completed.json').read_text())
    assert done['status'] == 'completed'
    source = Path(done['results'])
    assert sha(source / 'findings.md') == done['report_sha256']
    with (source / 'success_rates.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 15
    cells = {(r['arm'], r['category']): r for r in rows}
    assert len(cells) == 15
    arms = ['none', 'current', 'future']
    categories = ['Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise', 'OOD']
    for arm in arms:
        for category in categories:
            row = cells[arm, category]
            assert int(row['trials']) == {'Clean': 20, 'OOD': 120}.get(category, 40)
            assert abs(float(row['success_rate_percent']) - 100 * int(row['successes']) / int(row['trials'])) < 1e-10
    from v34 import safe_storage
    safe_storage.BASE = HERE
    capacity = safe_storage.storage_check(5_000_000)
    out = source / 'presentation_v3'
    out.mkdir(exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    x = np.arange(5)
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    for i, (arm, label, color) in enumerate(zip(arms,
            ['No alignment', 'Current alignment', 'Future alignment'],
            ['#777777', '#4679BD', '#D88936'])):
        values = [float(cells[arm, c]['success_rate_percent']) for c in categories]
        bars = ax.bar(x + (i-1)*.25, values, width=.23, color=color, label=label)
        # Integer percentages avoid crowded 100.0% labels at the clean ceiling.
        ax.bar_label(bars, labels=[f'{v:.1f}'.rstrip('0').rstrip('.') + '%' for v in values], fontsize=9, padding=3)
    ax.set_xticks(x, ['Clean', 'Lighting', 'Background', 'Sensor', 'OOD overall'])
    ax.set_ylabel('Success rate (%)')
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, 1.17), ncol=3)
    fig.text(.5, .01, '1 seed | exposed LIBERO-Plus development subset | 7,500 updates', ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .04, 1, .98])
    for extension in ['png', 'pdf']:
        fig.savefig(out / f'success_rates.{extension}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    report = (source / 'findings.md').read_text()
    report += '\n图表排版第三版：只缩短整数百分比标签；原始统计和主报告保持不变。\n'
    (out / 'findings.md').write_text(report)
    result = dict(status='completed_presentation_only', utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  results=str(out), original_completed_report=str(source / 'findings.md'),
                  original_report_sha256=done['report_sha256'], source_rates_sha256=sha(source / 'success_rates.csv'),
                  primary_summary_sha256=done['source_summary_sha256'],
                  report_sha256=sha(out / 'findings.md'), figure_sha256=sha(out / 'success_rates.png'),
                  source_code_sha256=sha(__file__), capacity=capacity, new_training_updates=0, new_rollouts=0)
    (out / 'provenance.json').write_text(json.dumps(result, indent=2)+'\n')
    (HERE / 'presentation_v3_completed.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
