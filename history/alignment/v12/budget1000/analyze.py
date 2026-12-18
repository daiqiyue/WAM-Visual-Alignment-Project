"""Audit actual paired trials and preserve both gains and losses, including subsets."""
import csv
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np

BASE = Path(__file__).resolve().parent; EXP = BASE.parent; ROOT = EXP.parents[1]
LABELS = ['Video_memory_consistency', 'Action_readout_consistency']


def read(path): return json.loads(Path(path).read_text()) if Path(path).exists() else None
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value): return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def csv_write(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    plan = read(BASE / 'evidence/control1000_plan.json')
    assert plan is not None, 'No completed-training/evaluation plan; new success rate unavailable'
    assert digest({k: v for k, v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    for name, expected in plan['sources'].items(): assert sha(ROOT / name) == expected, name
    old = read(ROOT / 'alignment/v8/evidence/control2000_plan.json')
    cases = plan['cases']; count = len(cases)
    assert all(c in old['cases'] for c in cases) and count in [30, 40]
    models = [(label, plan, next(m for m in plan['models'] if m['mode'] == mode),
               BASE / 'outputs/matched1000_attempt0' / mode / 'seed0')
              for label, mode in [('Video_memory_consistency', 'memory_consistency'),
                                  ('Action_readout_consistency', 'action_readout_consistency')]]
    rows, observed, sources = [], {}, {}
    for label, selected_plan, model, out in models:
        contract = digest(dict(plan=selected_plan['identity_sha256'], model=model, sources=selected_plan['sources']))
        for case in cases:
            dest = out / case['suite'] / case['case_id']; meta = read(dest / 'metadata.json')
            valid = bool(meta and meta.get('status') == 'completed' and meta.get('v6_contract') == contract)
            row = dict(model=label, case_id=case['case_id'], task_index=case['task_index'], base_task_name=case['spec']['base_task_name'],
                suite=case['suite'], category=case['category'], Plus_id=case['spec'].get('id'), Plus_name=case['spec'].get('name'),
                status='completed' if valid else 'not_run_or_invalid', success=None, steps=None, termination_reason=None,
                metadata=str(dest / 'metadata.json'), checkpoint_sha256=model['sha256'], plan_sha256=selected_plan['identity_sha256'],
                video=str((dest / 'simulator_rollout.mp4').resolve()) if (dest / 'simulator_rollout.mp4').exists() else None,
                reset_cache_RNG_actions_verified=False, source='new matched1000 budget-constrained development')
            if valid:
                assert isinstance(meta['success'], bool) and meta['checkpoint_sha256'] == model['sha256']
                assert meta['case_id'] == case['case_id'] and meta['task_index'] == case['task_index']
                assert meta['reset_and_all_chunk_seeds_verified'] and not meta.get('exceptions', [])
                reset = read(dest / 'reset.json'); seed = case['spec']['policy_seed']
                assert reset['counter'] == 0 and reset['reference_cache_entries_after'] == 0 and reset['RNG_seed'] == seed
                trace = [json.loads(s) for s in (dest / 'action_trace.jsonl').read_text().splitlines()]
                assert len(trace) == (meta['steps'] + 7) // 8
                assert all(t['chunk'] == i and t['counter_before'] == i and t['video_seed'] == seed + i and t['action_seed'] == seed + i + 1 and t['all_finite'] for i, t in enumerate(trace))
                actions = np.load(dest / 'actions.npy'); state = np.load(dest / 'initial_sim_state.npy'); inputs = read(dest / 'first_input.json')
                assert actions.shape == (meta['steps'], 7) and np.isfinite(actions).all() and np.isfinite(state).all() and inputs is not None
                observed[label, case['case_id']] = dict(state=state, inputs=inputs, actions=actions, success=meta['success'])
                row.update(success=meta['success'], steps=meta['steps'], termination_reason=meta['termination_reason'], reset_cache_RNG_actions_verified=True)
                sources[str((dest / 'metadata.json').relative_to(ROOT))] = sha(dest / 'metadata.json')
            rows.append(row)
    pairs = []
    for control in LABELS[:-1]:
        for case in cases:
            a = observed.get((control, case['case_id'])); b = observed.get((LABELS[-1], case['case_id']))
            if a is None or b is None: continue
            assert np.array_equal(a['state'], b['state']) and a['inputs'] == b['inputs'], ('Unpaired initial state/input', case['case_id'])
            n = min(8, len(a['actions']), len(b['actions'])); difference = a['actions'][:n] - b['actions'][:n]
            pairs.append(dict(method=LABELS[-1], control=control, case_id=case['case_id'], task_index=case['task_index'], suite=case['suite'], category=case['category'],
                control_success=a['success'], method_success=b['success'], comparison='gain' if b['success'] and not a['success'] else 'loss' if a['success'] and not b['success'] else 'both_success' if a['success'] else 'both_failure',
                initial_physics_exact=True, initial_input_exact=True,
                first_chunk_translation_command_RMS=float(np.sqrt(np.mean(difference[:, :3] ** 2))),
                first_chunk_rotation_command_RMS=float(np.sqrt(np.mean(difference[:, 3:6] ** 2))),
                first_chunk_gripper_disagreements=int(np.count_nonzero(difference[:, 6]))))
    summary = []
    groups = [('Clean', 'suite', 'clean'), ('OOD', 'suite', 'plus'), ('Light', 'category', 'Light Conditions'),
              ('Background', 'category', 'Background Textures'), ('Sensor', 'category', 'Sensor Noise')]
    for label in LABELS:
        for group, key, value in groups:
            selected = [r for r in rows if r['model'] == label and r[key] == value]
            valid = [r for r in selected if r['status'] == 'completed']
            successes = sum(r['success'] for r in valid) if valid else None
            summary.append(dict(model=label, group=group, completed=len(valid), planned=len(selected), successes=successes, success_rate=successes / len(valid) if valid else None))
    new_rows = [r for r in rows if r['model'] == LABELS[-1]]
    complete = all(r['status'] == 'completed' for r in new_rows)
    jobs = [('smoke', read(EXP / 'evidence/smoke_job.json')), ('full', read(EXP / 'evidence/full_job.json')), ('evaluation', read(BASE / 'evidence/evaluation_job.json'))]
    costs = {}
    for phase, handle in jobs:
        if not handle: continue
        job = handle['job_id']
        raw = subprocess.run(['sacct', '-j', job, '-X', '-nP', '--format=JobIDRaw,State,ElapsedRaw,ExitCode'], capture_output=True, text=True, check=True, timeout=20).stdout
        record = next(line.split('|') for line in raw.splitlines() if line.startswith(job + '|'))
        costs[phase] = dict(job_id=job, state=record[1], GPU_seconds=int(record[2]), exit_code=record[3], raw=raw)
    proof = dict(status='completed_fixed_development_subset' if complete else 'partial_or_not_run', checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        planned_new_trials=count * 2, valid_new_trials=sum(r['status'] == 'completed' for r in rows), paired_starts_verified=len(pairs), expected_paired_starts=count,
        summary=summary, accounting=costs, total_cohort_GPU_seconds=11737 + sum(c['GPU_seconds'] for c in costs.values()), metadata_sha256=sources,
        human_reviews=0, formal_or_reserved=False, matched_training_updates=1000, original_2000_completed=False, scope='single training seed and exposed development subset, not full LIBERO-Plus')
    if complete: assert len(pairs) == count
    (BASE / 'evidence/closedloop_summary.json').write_text(json.dumps(proof, indent=2) + '\n')
    csv_write(BASE / 'closedloop_by_case.csv', rows); csv_write(BASE / 'closedloop_success_summary.csv', summary)
    if pairs: csv_write(BASE / 'closedloop_paired_cases.csv', pairs)
    lines = ['# Matched1000 video-memory versus action-readout consistency: actual outcomes', '',
        f'New valid trials:{proof["valid_new_trials"]}/{count * 2}; paired starts:{len(pairs)}/{count}.', '',
        '|Model|Clean|OOD|Light|Background|Sensor|', '|---|---:|---:|---:|---:|---:|']
    for label in LABELS:
        cells = []
        for group, _, _ in groups:
            r = next(r for r in summary if r['model'] == label and r['group'] == group)
            cells.append('unavailable' if not r['completed'] else f'{r["successes"]}/{r["completed"]} ({r["success_rate"] * 100:.1f}%)' + (' partial' if r['completed'] != r['planned'] else ''))
        lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    for control in LABELS[:-1]:
        lines += ['', f'Against {control}:']
        for direction in ['gain', 'loss']:
            selected = [r['case_id'] for r in pairs if r['control'] == control and r['comparison'] == direction]
            lines.append(f'- {direction}: ' + (', '.join(selected) if selected else 'none among currently valid pairs'))
    lines += ['', 'Pairs share initial physical state/input and RNG rules; subsequent states naturally diverge. Real step-limit failures are retained, infrastructure failures are separate. These exposed single-seed cases neither demonstrate population significance nor validate a general OOD-near-clean claim. Full original v3 results are unchanged.', '',
              'Both models use1000 updates; the original2000 plan was stopped for measured cost before any new rollout, not completed. All per-case videos are linked in closedloop_by_case.csv, including successes, losses and unchanged cases. No human semantic review is claimed.']
    (BASE / 'closedloop_report.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({k: proof[k] for k in ['status', 'valid_new_trials', 'planned_new_trials', 'paired_starts_verified', 'total_cohort_GPU_seconds']}), flush=True)


if __name__ == '__main__': main()
