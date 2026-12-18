"""Read the existing full run; no model import, update, or evaluation."""
import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
FIELDS = [
    'sample', 'action_loss', 'clean_action_loss', 'augmented_action_loss',
    'alignment_loss', 'video_loss', 'grad_norm', 'augmentation', 'alignment_weight',
]


def main():
    plan = json.loads((BASE / 'training_plan.json').read_text())
    full = BASE / 'outputs' / plan['labels']['full'] / 'native_official_memory/seed0'
    smoke = BASE / 'outputs' / plan['labels']['smoke'] / 'native_official_memory/seed0'
    snapshot = (full / 'updates.jsonl').read_bytes()
    # The training writer can be appending its next row at read time.
    lines = snapshot.splitlines(keepends=True)
    complete = b''.join(line for line in lines if line.endswith(b'\n'))
    rows = [json.loads(line) for line in complete.splitlines()]
    short = [json.loads(line) for line in (smoke / 'updates.jsonl').read_text().splitlines()]
    assert len(rows) >= 16 and len(short) == 16
    assert [row['sample'] for row in rows] == plan['training_sequence'][:len(rows)]
    for index in range(16):
        assert all(rows[index][key] == short[index][key] for key in FIELDS), index
    anchors = json.loads((full / 'initial_C0_reference_anchors.json').read_text())
    assert anchors == json.loads((smoke / 'initial_C0_reference_anchors.json').read_text())
    assert anchors['passed'] and anchors['hidden_states_on_disk'] == 0
    times = [row['seconds'] for row in rows[10:]]
    assert times and all(math.isfinite(value) and value > 0 for value in times)
    accounting = subprocess.check_output([
        'sacct', '-n', '-P', '-j', '6911229',
        '--format=JobID,State,ElapsedRaw,TimeLimit,ExitCode',
    ], text=True)
    job = next(line.split('|') for line in accounting.splitlines()
               if line.split('|')[0] == '6911229')
    result = dict(
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        state='completed_CPU_prefix_and_timing_read_only',
        training_plan_sha256=plan['identity_sha256'],
        GPU_job='6911229', actual_job_state=job[1], elapsed_GPU_seconds=int(job[2]),
        wall_time_limit=job[3], observed_updates=len(rows), planned_updates=5000,
        prefix16_all9_fields_bit_exact=True, compared_fields=FIELDS,
        initial_C0_reference_RAM_anchor_hashes_exact=True,
        full_updates_snapshot_sha256=hashlib.sha256(complete).hexdigest(),
        initial10_update_timings_excluded=True, observed_update_timings=len(times),
        mean_update_seconds=statistics.mean(times),
        median_update_seconds=statistics.median(times),
        update_only_5000_projection_seconds=5000 * statistics.mean(times),
        timing_scope='Update-only logged wall time; excludes initialization, validation, '
                     'checkpoint I/O, recovery and job overhead. Not a promised finish time.',
        unique_train_episodes=len({row['episode_index'] for row in rows}),
        unique_train_windows=len({row['sample'] for row in rows}),
        full_checkpoint_recovery='pending actual completion and CPU admission',
        new_GPU_jobs=0, new_validation_computation=0, new_rollouts=0,
        new_success_rate=None, goal_achieved=False,
        limits='Prefix replay demonstrates deterministic independent initialization, '
               'not convergence or OOD benefit. Full parameters are not compared at '
               'the live prefix; complete recovery remains separately gated.',
    )
    destination = HERE / ('prefix_timing_' + datetime.datetime.now(
        datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '.json')
    with destination.open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(path=str(destination), **result), indent=2))


if __name__ == '__main__':
    main()
