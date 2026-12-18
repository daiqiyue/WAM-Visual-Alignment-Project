"""Freeze the actual-model, no-update reference qualification before submission."""
import ast
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / 'alignment/native_kv_weight_followup'
OLD = ROOT / 'alignment/native_kv_alignment_followup'


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert not (HERE / 'plan.json').exists()
    pointer = read(BASE / 'results_review/LATEST.json')
    assert pointer['status'] == 'completed' and pointer['cpu_job'] == '7286116'
    report = Path(pointer['path']) / 'summary.json'
    assert sha(report) == pointer['summary_sha256']
    completed = read(BASE / 'development/summary.json')
    assert completed['new_scored_rollouts'] == 140
    cpu = read(HERE.parent / 'independently_verified.json')
    assert cpu['all_eight_CPU_properties_passed'] and cpu['CPU_job'] == '7285875'
    jobs = subprocess.run(['sacct', '-X', '-j', '7286116,7285875', '--noheader',
                           '--parsable2', '--format=JobIDRaw,State,ExitCode'],
                          capture_output=True, text=True, check=True).stdout
    assert all(f'{j}|COMPLETED|0:0' in jobs for j in ('7286116', '7285875'))
    p = read(BASE / 'segmented_plan.json')
    indices = p['auxiliary_validation_indices']
    assert len(indices) == len(set(indices)) == 20
    high_csv = BASE / 'learning_review/CPU_7273788/validation_by_window.csv'
    low_csv = OLD / 'learning_review/CPU_7262994/validation_by_window.csv'
    points = []
    for label, point, checkpoint_plan, csv_path, arm in [
        ('common_10k', p['initialization'], Path(p['parent_checkpoint_plan']), high_csv, None),
        ('matched_native', p['matched_native_endpoint'], ROOT / 'alignment/v216_contact_direct/production/plan.json', low_csv, 'matched_native'),
        ('weight_001', dict(step=15000, **{k: read(OLD / 'training_verified.json')['result'][k] for k in ('checkpoint', 'fingerprint')}), OLD / 'segmented_plan.json', low_csv, 'joint_current_kv'),
        ('weight_01', dict(step=15000, **{k: read(BASE / 'training_verified.json')['result'][k] for k in ('checkpoint', 'fingerprint')}), BASE / 'segmented_plan.json', high_csv, None),
    ]:
        with csv_path.open() as stream:
            rows = [r for r in csv.DictReader(stream) if int(r['step']) == point['step']
                    and (arm is None or r['arm'] == arm)]
        assert len(rows) == 142
        by_index = {int(r['index']): r for r in rows}
        expected = {str(i): dict(key=by_index[i]['key'], episode=int(by_index[i]['episode']),
                                action_fm=float(by_index[i]['action_fm'])) for i in indices}
        assert len({r['episode'] for r in expected.values()}) == 10
        points.append(dict(label=label, step=point['step'],
                           receipt=point.get('receipt', point.get('checkpoint')),
                           fingerprint=point['fingerprint'], checkpoint_plan=str(checkpoint_plan),
                           expected_validation=expected))
    assert all([(k, v['key'], v['episode']) for k, v in x['expected_validation'].items()] ==
               [(k, v['key'], v['episode']) for k, v in points[0]['expected_validation'].items()] for x in points)
    paths = [Path(__file__), HERE / 'run.py', HERE / 'GPU.sbatch', HERE.parent / 'reference.py',
             HERE.parent / 'independently_verified.json', HERE.parent / 'CPU_7285875/summary.json',
             BASE / 'results_review/LATEST.json', report, BASE / 'development/summary.json',
             BASE / 'training_verified.json', OLD / 'training_verified.json', high_csv, low_csv,
             ROOT / 'alignment/v92_checkpoint_io/checkpoint.py',
             ROOT / 'alignment/v84_head_fit/checkpoint.py',
             ROOT / 'alignment/v508_paired_visual_training_path/losses.py']
    paths += [Path(x['checkpoint_plan']) for x in points]
    sources = {str((ROOT / name).resolve()): value for name, value in p['sources'].items()}
    sources.update({str(x.resolve()): sha(x) for x in paths})
    assert all(sha(path) == value for path, value in sources.items())
    for name in ('run.py', 'prepare.py'): ast.parse((HERE / name).read_text())
    subprocess.run(['bash', '-n', str(HERE / 'GPU.sbatch')], check=True)
    plan = dict(created_utc=datetime.now(timezone.utc).isoformat(), sources=sources,
                previous_completed_report=pointer, primitive_CPU=cpu, points=points,
                validation_indices=indices, independent_validation_episodes=10,
                policy_optimizer_updates=0, scored_rollouts=0, new_Shared_assets=0,
                expected_trainable_tensors=336, expected_trainable_elements=8160256,
                native_action_training_repeats=4,
                comparisons='Exact archived FM and exact fixed common-C0 reference at all four endpoints; no tolerance relaxation.',
                future_RGB_tripwire_points=['common_10k', 'weight_01'],
                scope='Actual-model reference qualification only. No new alignment method training or control-performance claim.')
    (HERE / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    print('Prepared fixed20 clean validation windows at4 saved checkpoints;0 training or GPU calls.')


if __name__ == '__main__': main()
