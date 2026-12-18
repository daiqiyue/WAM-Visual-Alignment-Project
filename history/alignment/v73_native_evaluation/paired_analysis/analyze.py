"""Supplemental CPU analysis of all420 already-validated development rollouts.

This does not choose models, edit the frozen scientific pipeline, or run policies.
"""
import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
ARMS = ['none', 'current', 'future']
CATEGORIES = ['Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise', 'OOD']
CONTRASTS = [('current', 'none'), ('future', 'none'), ('future', 'current')]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def selected(case, category):
    return case['category'] != 'Clean' if category == 'OOD' else case['category'] == category


def check_registry():
    p = read(HERE / 'protocol.json')
    assert p['identity_sha256'] == identity({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert sha(__file__) == p['analysis_source_sha256']
    manifest = read(BASE / 'case_manifest.json')
    assert manifest['identity_sha256'] == p['case_manifest_identity_sha256']
    assert sha(BASE / 'case_manifest.json') == p['case_manifest_file_sha256']
    cases = manifest['cases']
    assert len(cases) == 140 and len({c['case_id'] for c in cases}) == 140
    for category in CATEGORIES:
        for task in range(10):
            count = sum(c['task_index'] == task and selected(c, category) for c in cases)
            assert count == {'Clean': 2, 'OOD': 12}.get(category, 4), (category, task, count)
    assert p['contrasts'] == [list(x) for x in CONTRASTS]
    return p, cases


def interval(task_values, draws):
    values = np.asarray(task_values, dtype=float)
    assert values.shape == (10,) and np.isfinite(values).all()
    low, high = np.quantile(values[draws].mean(axis=1), [.025, .975])
    return dict(low=float(low), high=float(high), units='percentage points')


def main(check_only=False):
    protocol, cases = check_registry()
    if check_only:
        # Arithmetic checks only, not fabricated evaluation observations.
        draws = np.random.default_rng(protocol['bootstrap_seed']).integers(0, 10, size=(protocol['bootstrap_draws'], 10))
        assert interval([0.] * 10, draws) == dict(low=0., high=0., units='percentage points')
        assert interval([100.] * 10, draws) == dict(low=100., high=100., units='percentage points')
        print(json.dumps(dict(status='completed_CPU_protocol_and_arithmetic_check',
            cases=len(cases), new_training_updates=0, new_scored_rollouts=0,
            evaluated_models=False, protocol_sha256=protocol['identity_sha256'])))
        return
    completed = read(BASE / 'evaluation_completed.json')
    assert completed['status'] == 'completed' and completed['new_valid_rollouts'] == 420
    summary_path = Path(completed['summary'])
    assert sha(summary_path) == completed['summary_sha256']
    summary = read(summary_path)
    assert summary['case_manifest_sha256'] == protocol['case_manifest_identity_sha256']
    assert summary['new_valid_rollouts'] == 420 and summary['status'] == 'completed'
    result_csv = summary_path.with_name('rollouts.csv')
    with result_csv.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 420
    cells = {(r['arm'], r['case_id']): r for r in rows}
    assert len(cells) == 420
    assert set(cells) == {(arm, c['case_id']) for arm in ARMS for c in cases}
    for arm in ARMS:
        assert summary['models'][arm]['step'] == 20000
        for case in cases:
            row = cells[arm, case['case_id']]
            assert row['checkpoint_sha256'] == summary['models'][arm]['sha256']
            assert int(row['task_index']) == case['task_index']
            assert row['category'] == case['category'] and row['success'] in ['0', '1']
            metadata = read(row['metadata'])
            assert metadata['v73_completed'] and metadata['status'] == 'completed'
            assert isinstance(metadata['success'], bool)
            assert int(metadata['success']) == int(row['success'])
            assert metadata['steps'] == int(row['steps'])
            assert Path(row['video']).is_file()
    draws = np.random.default_rng(protocol['bootstrap_seed']).integers(0, 10, size=(protocol['bootstrap_draws'], 10))
    contrasts, case_pairs, gaps = [], [], []
    for treatment, control in CONTRASTS:
        for category in CATEGORIES:
            chosen = [c for c in cases if selected(c, category)]
            wins, losses, task_deltas = [], [], []
            for case in chosen:
                a, b = cells[treatment, case['case_id']], cells[control, case['case_id']]
                delta = int(a['success']) - int(b['success'])
                if delta == 1:
                    wins.append(case['case_id'])
                if delta == -1:
                    losses.append(case['case_id'])
                if category != 'OOD':
                    case_pairs.append(dict(treatment=treatment, control=control, category=category,
                        case_id=case['case_id'], task_index=case['task_index'],
                        treatment_success=int(a['success']), control_success=int(b['success']),
                        delta=delta, treatment_video=a['video'], control_video=b['video']))
            for task in range(10):
                group = [c for c in chosen if c['task_index'] == task]
                task_deltas.append(100 * np.mean([int(cells[treatment, c['case_id']]['success']) -
                    int(cells[control, c['case_id']]['success']) for c in group]))
            delta = 100 * (len(wins) - len(losses)) / len(chosen)
            assert abs(delta - np.mean(task_deltas)) < 1e-10
            contrasts.append(dict(treatment=treatment, control=control, category=category,
                trials=len(chosen), treatment_successes=sum(int(cells[treatment, c['case_id']]['success']) for c in chosen),
                control_successes=sum(int(cells[control, c['case_id']]['success']) for c in chosen),
                delta_percentage_points=delta, wins=wins, losses=losses,
                per_task_delta_percentage_points=task_deltas,
                descriptive_task_cluster_bootstrap95=interval(task_deltas, draws)))
    for arm in ARMS:
        per_task_gap = []
        for task in range(10):
            clean = [c for c in cases if c['task_index'] == task and c['category'] == 'Clean']
            ood = [c for c in cases if c['task_index'] == task and c['category'] != 'Clean']
            per_task_gap.append(100 * (np.mean([int(cells[arm, c['case_id']]['success']) for c in clean]) -
                np.mean([int(cells[arm, c['case_id']]['success']) for c in ood])))
        gaps.append(dict(arm=arm, clean_minus_OOD_percentage_points=float(np.mean(per_task_gap)),
            per_task_gap=per_task_gap, descriptive_task_cluster_bootstrap95=interval(per_task_gap, draws)))
    # Cross-check the frozen primary analyzer's every success count and paired list.
    for rate in summary['rates']:
        group = [c for c in cases if selected(c, rate['category'])]
        arm = rate['arm']
        assert rate['successes'] == sum(int(cells[arm, c['case_id']]['success']) for c in group)
        assert rate['trials'] == len(group)
        for delta, field in [(1, 'wins_vs_none'), (-1, 'losses_vs_none')]:
            expected = [c['case_id'] for c in group if int(cells[arm, c['case_id']]['success']) -
                int(cells['none', c['case_id']]['success']) == delta]
            assert sorted(rate[field]) == sorted(expected)
    # Assets remain in the shared storage; use the same actual-capacity guard.
    import sys
    sys.path.insert(0, str(BASE.parents[1] / 'alignment'))
    from v34 import safe_storage
    safe_storage.BASE = HERE
    capacity = safe_storage.storage_check(10_000_000)
    stamp = datetime.datetime.now(datetime.timezone.utc)
    out = summary_path.parent / 'paired_analysis' / stamp.strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True, exist_ok=False)
    report = dict(status='completed', utc=stamp.isoformat(), protocol=protocol,
        source_summary_sha256=sha(summary_path), source_rollouts_sha256=sha(result_csv),
        contrasts=contrasts, clean_OOD_gaps=gaps, new_scored_rollouts=0, capacity=capacity,
        limitations='One seed, ten tasks, exposed development variants. Task-bootstrap intervals describe this sample; not unseen-test confirmation, seed uncertainty, or proof of general robustness.')
    (out / 'paired_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    with (out / 'case_pairs.csv').open('x') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(case_pairs[0]))
        writer.writeheader()
        writer.writerows(case_pairs)
    (HERE / 'completed.json').write_text(json.dumps(dict(status='completed', results=str(out),
        report_sha256=sha(out / 'paired_summary.json'), protocol_sha256=protocol['identity_sha256']), indent=2) + '\n')
    print(json.dumps(dict(status='completed', results=str(out), new_scored_rollouts=0)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    main(parser.parse_args().check)
