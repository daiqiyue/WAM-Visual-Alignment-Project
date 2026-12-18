"""Audit actual new H17 trials against the two locked, reused v7 controls."""
import argparse
import csv
import datetime
import hashlib
import html
import json
from pathlib import Path
import subprocess
import numpy as np

BASE = Path(__file__).resolve().parent
EXPERIMENT = BASE.parent
ROOT = EXPERIMENT.parents[1]
LABELS = ['no_alignment', 'Theia_H8', 'Theia_H17']


def read(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csv_write(path, rows):
    assert rows
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def verify_plan(plan):
    assert digest({k: v for k, v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    for relative, expected in plan['sources'].items():
        assert sha(ROOT / relative) == expected, relative


def collect():
    old = read(ROOT / 'alignment/v7/evidence/control2000_plan.json')
    training = read(EXPERIMENT / 'evidence/smoke_plan.json')
    new = read(BASE / 'evidence/control2000_plan.json')
    verify_plan(old); verify_plan(training)
    cases = training['evaluation_cases']
    assert cases == old['cases'] and len(cases) == 40
    if new:
        verify_plan(new); assert new['cases'] == cases
    views = []
    for label, mode in [('no_alignment', 'warm_baseline'), ('Theia_H8', 'warm_theia')]:
        model = next(m for m in old['models'] if m['mode'] == mode)
        views.append((label, old, model, ROOT / 'alignment/v7/outputs/control2000_attempt0' / mode / 'seed0'))
    views.append(('Theia_H17', new, new['models'][0] if new else None,
                  BASE / 'outputs/control2000_attempt0/warm_theia/seed0'))
    rows = []; observed = {}; statuses = {}; source_hashes = {}
    for label, plan, model, out in views:
        statuses[label] = read(out / 'status.json')
        contract = digest(dict(plan=plan['identity_sha256'], model=model, sources=plan['sources'])) if plan else None
        for case in cases:
            dest = out / case['suite'] / case['case_id']; meta = read(dest / 'metadata.json')
            valid = bool(model and meta and meta.get('status') == 'completed' and meta.get('v6_contract') == contract)
            row = dict(model=label, mode=model['mode'] if model else 'warm_theia', training_seed=0,
                       checkpoint_step=2000, case_id=case['case_id'], task_index=case['task_index'],
                       base_task_name=case['spec']['base_task_name'], suite=case['suite'], category=case['category'],
                       Plus_id=case['spec'].get('id'), Plus_name=case['spec'].get('name'),
                       status='completed' if valid else ('unverified_completed' if meta and meta.get('status') == 'completed' else meta.get('status') if meta else 'not_run'),
                       success=None, steps=None, termination_reason=None, metadata=str(dest / 'metadata.json'),
                       checkpoint_sha256=model['sha256'] if model else None,
                       plan_sha256=plan['identity_sha256'] if plan else None,
                       source='new v10 development' if label == 'Theia_H17' else 'reused completed v7 development',
                       video=str((dest / 'simulator_rollout.mp4').resolve()) if (dest / 'simulator_rollout.mp4').exists() else None,
                       reset_cache_RNG_actions_verified=None, human_failure_annotation='unavailable')
            if valid:
                assert isinstance(meta['success'], bool)
                assert meta['checkpoint_sha256'] == model['sha256']
                assert meta['case_id'] == case['case_id'] and meta['task_index'] == case['task_index']
                assert meta['reset_and_all_chunk_seeds_verified']
                reset = read(dest / 'reset.json'); seed = case['spec']['policy_seed']
                assert reset['counter'] == 0 and reset['reference_cache_entries_after'] == 0 and reset['RNG_seed'] == seed
                trace = [json.loads(line) for line in (dest / 'action_trace.jsonl').read_text().splitlines()]
                assert len(trace) == (meta['steps'] + 7) // 8
                assert all(t['chunk'] == i and t['counter_before'] == i and t['video_seed'] == seed + i
                           and t['action_seed'] == seed + i + 1 and t['all_finite'] for i, t in enumerate(trace))
                actions = np.load(dest / 'actions.npy'); state = np.load(dest / 'initial_sim_state.npy')
                assert actions.shape == (meta['steps'], 7) and np.isfinite(actions).all() and np.isfinite(state).all()
                inputs = read(dest / 'first_input.json'); assert inputs is not None
                observed[label, case['case_id']] = dict(state=state, inputs=inputs, actions=actions)
                row.update(success=bool(meta['success']), steps=meta['steps'], termination_reason=meta['termination_reason'],
                           reset_cache_RNG_actions_verified=True)
                source_hashes[str((dest / 'metadata.json').relative_to(ROOT))] = sha(dest / 'metadata.json')
            rows.append(row)
    indexed = {(r['model'], r['case_id']): r for r in rows}
    pairs = []
    for method, control in [('Theia_H8', 'no_alignment'), ('Theia_H17', 'no_alignment'), ('Theia_H17', 'Theia_H8')]:
        for case in cases:
            key = case['case_id']; a = observed.get((control, key)); b = observed.get((method, key))
            row = dict(method=method, control=control, case_id=key, task_index=case['task_index'],
                       suite=case['suite'], category=case['category'],
                       control_success=indexed[control, key]['success'], method_success=indexed[method, key]['success'],
                       paired=False, initial_physics_exact=None, initial_input_exact=None, comparison=None,
                       first_chunk_translation_command_RMS=None, first_chunk_rotation_command_RMS=None,
                       first_chunk_gripper_disagreements=None)
            if a is not None and b is not None:
                assert np.array_equal(a['state'], b['state']) and a['inputs'] == b['inputs'], ('Unpaired start', method, key)
                n = min(8, len(a['actions']), len(b['actions']))
                diff = a['actions'][:n] - b['actions'][:n]
                left = row['control_success']; right = row['method_success']
                row.update(paired=True, initial_physics_exact=True, initial_input_exact=True,
                           comparison='gain' if right and not left else 'loss' if left and not right else 'both_success' if left else 'both_failure',
                           first_chunk_translation_command_RMS=float(np.sqrt(np.mean(diff[:, :3] ** 2))),
                           first_chunk_rotation_command_RMS=float(np.sqrt(np.mean(diff[:, 3:6] ** 2))),
                           first_chunk_gripper_disagreements=int(np.count_nonzero(diff[:, 6])))
            pairs.append(row)
    return cases, rows, pairs, statuses, source_hashes


def summarize(rows):
    result = []
    for label in LABELS:
        for group, key, value in [('Clean', 'suite', 'clean'), ('OOD', 'suite', 'plus'),
                                  ('Light', 'category', 'Light Conditions'),
                                  ('Background', 'category', 'Background Textures'), ('Sensor', 'category', 'Sensor Noise')]:
            selected = [r for r in rows if r['model'] == label and r[key] == value]
            valid = [r for r in selected if r['status'] == 'completed']
            successes = sum(r['success'] for r in valid) if valid else None
            result.append(dict(model=label, group=group, completed=len(valid), planned=len(selected),
                               successes=successes, success_rate=successes / len(valid) if valid else None))
    return result


def accounting():
    handles = [('smoke', '6866335'), ('training', '6866481')]
    evaluation = read(EXPERIMENT / 'evidence/evaluation_job.json')
    if evaluation: handles.append(('evaluation', evaluation['job_id']))
    result = {}
    for phase, job in handles:
        try:
            raw = subprocess.run(['sacct', '-j', job, '-X', '-nP', '--format=JobIDRaw,State,ElapsedRaw,ExitCode'],
                                 capture_output=True, text=True, check=True, timeout=15).stdout
            row = next(line.split('|') for line in raw.splitlines() if line.startswith(job + '|'))
            result[phase] = dict(job_id=job, state=row[1], allocated_GPU_seconds=int(row[2]), exit_code=row[3], raw=raw)
        except Exception as exc:
            result[phase] = dict(job_id=job, state='unavailable', allocated_GPU_seconds=None, error=str(exc))
    return result


def report(cases, rows, pairs, statuses, source_hashes, destination=None):
    destination = Path(destination or BASE).resolve()
    assert destination.is_relative_to(EXPERIMENT)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'evidence').mkdir(exist_ok=True)
    summary = summarize(rows)
    new = [r for r in rows if r['model'] == 'Theia_H17']
    complete = all(r['status'] == 'completed' for r in new)
    costs = accounting()
    completed_new = sum(r['status'] == 'completed' for r in new)
    new_pairs = [r for r in pairs if r['method'] == 'Theia_H17']
    proof = dict(status='completed40_valid_new_trials' if complete else 'partial_or_not_run',
                 checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 new_valid_trials=completed_new, new_planned_trials=40,
                 reused_valid_trials=sum(r['status'] == 'completed' for r in rows if r['model'] != 'Theia_H17'),
                 new_initial_pairs_verified=sum(r['paired'] for r in new_pairs), expected_new_initial_pairs=80,
                 summary=summary, inference_metrics={k: v.get('neural_chunk_latency_seconds') if v else None for k, v in statuses.items()},
                 policy_failure_reasons={label: {reason: sum(r['status'] == 'completed' and r['success'] is False and r['termination_reason'] == reason for r in rows if r['model'] == label)
                    for reason in sorted({r['termination_reason'] for r in rows if r['model'] == label and r['status'] == 'completed' and not r['success']})} for label in LABELS},
                 accounting=costs, human_reviews=0, formal_or_heldout=False,
                 scope='single-seed exposed development; not full LIBERO-Plus', metadata_sha256=source_hashes)
    (destination / 'evidence/closedloop_summary.json').write_text(json.dumps(proof, indent=2) + '\n')
    csv_write(destination / 'closedloop_by_case.csv', rows)
    csv_write(destination / 'closedloop_success_summary.csv', summary)
    csv_write(destination / 'closedloop_paired_cases.csv', pairs)
    lines = ['# Theia-H17 matched development comparison', '',
             f'New valid trials: **{completed_new}/40**. Reused old controls:80 trials. New paired starts verified:{proof["new_initial_pairs_verified"]}/80.', '',
             '| Model | Clean | OOD | Light | Background | Sensor |', '|---|---:|---:|---:|---:|---:|']
    for label in LABELS:
        cells = []
        for group in ['Clean', 'OOD', 'Light', 'Background', 'Sensor']:
            r = next(r for r in summary if r['model'] == label and r['group'] == group)
            cells.append('not run' if r['completed'] == 0 else f'{r["successes"]}/{r["completed"]} ({r["success_rate"] * 100:.1f}%)' + (' partial' if r['completed'] != r['planned'] else ''))
        lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', 'Single training seed, fixed2000 endpoint and the same40 exposed development cases. Missing trials stay unavailable; real520-step limits remain policy failures. Partial rates are not a matched full-cohort effect.', '',
              '## All paired flips', '']
    for method, control in [('Theia_H17', 'no_alignment'), ('Theia_H17', 'Theia_H8')]:
        selected = [p for p in pairs if p['method'] == method and p['control'] == control and p['paired']]
        lines.append(f'{method} versus{control}: {len(selected)}/40 pairs available.')
        for p in selected:
            if p['comparison'] in ['gain', 'loss']:
                lines.append(f'- {p["case_id"]}: {p["category"]}, {p["comparison"]}.')
        if not selected: lines.append('No new matched outcome is available.')
    lines += ['', 'All initial simulator arrays and first observation/proprio/instruction hashes are compared exactly. Each trial checks counter/cache/RNG and every action chunk. Subsequent states naturally diverge. First-chunk action RMS is in controller command units, not a direct task-quality or physical-distance metric.',
              'Teacher source layer is the one changed factor relative to v7 Theia-H8; the no-alignment control also lacks the auxiliary teacher/projector objective. C0 sawlibero_all; posttraining usesLIBERO-10 only.',
              'Theia is not loaded/forwarded online, and its auxiliary projector is removed after restoring the checkpoint. No new visual teacher or original action-head replacement is introduced.',
              'No formal heldout trials or human semantic failure reviews were performed. Small exposed-development counts cannot establish universal robustness or significance. The historical v3 results are unchanged.']
    if complete:
        lines += ['', 'All40 new valid trials are present. The comparison requires reviewing both gains and losses and retained clean performance; it is not evidence by itself that OOD is close to clean or that the global goal is achieved.']
    (destination / 'closedloop_report.md').write_text('\n'.join(lines) + '\n')
    gallery = ['<!doctype html><meta charset="utf-8"><title>Theia H17 development videos</title>',
               '<h1>All40 cases and both reused controls</h1><p>Actual simulator observations; no success-only selection. No human failure annotation.</p>']
    for r in rows:
        gallery.append(f'<h3>{html.escape(r["model"])} / {html.escape(r["case_id"])} / {html.escape(r["category"])}</h3><p>{r["status"]}; success={r["success"]}</p>')
        if r['video']: gallery.append(f'<video controls preload="none" width="600" src="{html.escape(r["video"], quote=True)}"></video>')
    (destination / 'control_gallery.html').write_text('\n'.join(gallery))
    print(json.dumps(dict(status=proof['status'], new_valid=completed_new, reused_valid=proof['reused_valid_trials'], summary=summary), indent=2))


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, default=BASE)
    args = parser.parse_args()
    report(*collect(), destination=args.output)


if __name__ == '__main__':
    main()
