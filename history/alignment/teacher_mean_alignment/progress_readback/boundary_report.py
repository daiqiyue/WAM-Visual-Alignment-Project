"""Read-only CPU report for an actually committed training boundary.

Not a new training runner. Never changes jobs, checkpoints or model sources.
Only measured validation points enter the plots. Completion of a segment does
not imply completion of the 20k study or downstream closed-loop evaluation.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def main(arm):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    p = read(BASE / 'training_plans' / f'{arm}.json')
    assert all(sha(ROOT / n) == h for n, h in p['sources'].items())
    marker_path = BASE / f'{arm}_resume.json'
    marker = read(marker_path)
    assert marker['arm'] == arm and marker['plan'] == p['identity_sha256']
    qp = read(BASE / 'QUALIFICATION_VERIFIED.json')
    assert sha(qp['path']) == qp['sha256']
    q = read(qp['path'])['results'][arm]
    sources = {qp['path']: qp['sha256'], q['updates_path']: q['updates_sha256']}
    assert sha(q['updates_path']) == q['updates_sha256']
    rows = [json.loads(line) for line in Path(q['updates_path']).read_text().splitlines()]
    points = []
    end = 16
    segments = []
    for receipt in marker['history']:
        assert sha(receipt['path']) == receipt['sha256']
        sources[receipt['path']] = receipt['sha256']
        s = read(receipt['path'])
        assert s['arm'] == arm and s['plan'] == p['identity_sha256']
        assert s['begin_update_offset'] == end
        assert s['hot_restore_and_physical_action_exact']
        assert s['fixed_reference_fingerprint'] == p['initialization']['fingerprint']
        assert sha(s['updates_path']) == s['updates_sha256']
        sources[s['updates_path']] = s['updates_sha256']
        chunk = [json.loads(line) for line in Path(s['updates_path']).read_text().splitlines()]
        assert len(chunk) == s['retained_main_updates']
        rows.extend(chunk)
        for v in s['validation_files']:
            assert sha(v['path']) == v['sha256']
            sources[v['path']] = v['sha256']
            value = read(v['path'])
            assert len(value['windows']) == 142 and value['episodes'] == 71
            assert [r['index'] for r in value['windows']] == p['validation_indices']
            points.append(dict(new_updates=int(Path(v['path']).stem.split('_')[-1]) - 10000,
                               action_fm=value['action_fm'], action_mae=value['action_mae'],
                               teacher_mean_external=value['teacher_mean_MSE'][0],
                               teacher_mean_wrist=value['teacher_mean_MSE'][1],
                               task_mean_external=value['task_mean_MSE'][0],
                               task_mean_wrist=value['task_mean_MSE'][1]))
        segments.append(s)
        end = s['end_update_offset']
    assert end == marker['end_update_offset'] and len(rows) == end
    for row, spec in zip(rows, p['schedule'][:end], strict=True):
        assert row['step'] == spec['index'] + 1 and row['key'] == spec['reference']['key']
        assert row['mode'] == p['mode'] and row['mean_weight'] == p['mean_weight']
        assert row['reference_weight'] == 1
        assert all(np.isfinite(row[k]) for k in ('action', 'gradient_norm', 'reference_loss'))
    receipt = marker['checkpoint']
    checkpoint = Path(receipt['path'])
    assert checkpoint.stat().st_size == receipt['bytes'] and sha(checkpoint) == receipt['sha256']
    assert receipt['exact_training_resume_available']
    sources[str(checkpoint)] = receipt['sha256']
    points.sort(key=lambda r: r['new_updates'])
    assert len({r['new_updates'] for r in points}) == len(points)
    next_directory = Path(marker['segment']['path']).parent.parent / f"GPU_{marker['job']}_attempt_{marker['next_attempt']}"
    cold_path = next_directory / 'cold_next_update_verified.json'
    cold = read(cold_path) if cold_path.exists() else None
    if cold is not None:
        assert cold['step'] == 10001 + end and cold['full_state_and_loss_record_exact']
        sources[str(cold_path)] = sha(cold_path)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = BASE / 'progress_readback' / f'{arm}_boundary{end}_{stamp}'
    out.mkdir()
    (out / 'captured_resume.json').write_text(json.dumps(marker, indent=2) + '\n')
    with (out / 'validation_raw.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]))
        writer.writeheader(); writer.writerows(points)
    with (out / 'training_raw.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        writer.writeheader(); writer.writerows(rows)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for ax, key, title in zip(axes.flat,
            ('action_fm', 'action_mae', 'teacher_mean_external', 'teacher_mean_wrist'),
            ('Validation action flow loss', 'Validation normalized arm MAE',
             'External teacher-mean MSE', 'Wrist teacher-mean MSE')):
        ax.plot([v['new_updates'] for v in points], [v[key] for v in points], '-o', markersize=4)
        ax.set_title(title); ax.set_xlabel('New optimizer updates'); ax.grid(alpha=.2)
    fig.suptitle(f'{arm} | 142 windows / 71 independent validation episodes', fontsize=11)
    fig.tight_layout(); fig.savefig(out / 'validation_losses.png', dpi=180)
    fig.savefig(out / 'validation_losses.svg'); plt.close(fig)
    result = dict(status='completed_CPU_readback_of_committed_boundary', arm=arm,
                  retained_new_updates=end, source_digests_verified=len(p['sources']),
                  actual_unique_windows=len({r['key'] for r in rows}),
                  actual_train_episodes=len({s['window']['episode_index'] for s in p['schedule'][:end]}),
                  actual_video_updates=sum(r['video'] is not None for r in rows),
                  validation=points, latest_full_recovery=receipt,
                  GPU_hot_restore_and_physical_action_exact=True,
                  next_allocation_cold_next_update_verified=cold is not None,
                  actual_discarded_probe_updates_in_main_segments=sum(s['discarded_probe_updates'] for s in segments),
                  sources=sources, source_scope='Rolling checkpoint hash verified at CPU read time; lease may later be replaced by the declared next boundary. Not a new permanent checkpoint.',
                  new_closedloop_success_rate=None, full_study_complete=False)
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    (out / 'findings.md').write_text(
        f'# {arm}: committed {end} new optimizer updates\n\n'
        f"Actual {result['actual_unique_windows']} different windows / {result['actual_train_episodes']} train episodes. "
        f"Full checkpoint checksum and GPU hot recovery passed. Cold next-update evidence at read time: {cold is not None}.\n\n"
        'All plotted points are measured on the same 142 windows / 71 independent validation episodes. '
        'The rolling recovery lease is not a permanent intermediate checkpoint. '
        'This report contains no new closed-loop success rate or alignment-benefit claim.\n')
    pointer = dict(summary=str(out / 'summary.json'), sha256=sha(out / 'summary.json'),
                   report=str(out / 'findings.md'), validation_plot=str(out / 'validation_losses.png'))
    (BASE / 'progress_readback' / f'{arm}_BOUNDARY_LATEST.json').write_text(json.dumps(pointer, indent=2) + '\n')
    print(json.dumps(pointer), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=('mean_none', 'mean_task', 'mean_teacher'))
    main(parser.parse_args().arm)
