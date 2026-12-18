"""Audit30 new trials plus60 reused references; report every paired outcome."""
import datetime
import json
from pathlib import Path
import numpy as np
from .common import HERE, BASE, ROOT, PARENT, pipeline, verify_plan, read, sha, write_new, account
from .audit import references, audit_case, paired, write_csv

LABEL = 'calibrated_readout'
GROUPS = [('Clean', 'suite', 'clean'), ('OOD', 'suite', 'plus'),
          ('Light', 'category', 'Light Conditions'), ('Background', 'category', 'Background Textures'),
          ('Sensor', 'category', 'Sensor Noise')]


def main():
    training, frozen = pipeline()
    plan = verify_plan(HERE / 'evidence/evaluation_plan.json')
    assert plan['pipeline_sha256'] == frozen['identity_sha256']
    accounting = [account(phase) for phase in ['smoke', 'full', 'evaluation']]
    assert all(a['state'] in ['COMPLETED', 'TIMEOUT'] for a in accounting)
    allocated = sum(a['GPU_seconds'] for a in accounting); assert allocated <= 7200
    old, rows, observed = references()
    assert old['cases'] == plan['cases'] == training['cases'] and len(plan['models']) == 1
    model = plan['models'][0]
    out = BASE / 'outputs/control1000_attempt0' / model['mode'] / 'seed0'
    missing = [c['case_id'] for c in plan['cases'] if not (out / c['suite'] / c['case_id'] / 'metadata.json').exists()]
    if missing:
        write_new(HERE / 'evidence/partial_evaluation.json', dict(status='partial_not_completed',
            missing_cases=missing, accounting=accounting, actual_new_GPU_seconds=allocated,
            planned_new_trials=30, note='Missing infrastructure-interrupted cases are not policy failures. No overall comparison or reruns selected by success rate.'))
        print(json.dumps(dict(status='partial_not_completed', missing_cases=missing))); return
    status = read(out / 'status.json')
    assert status['status'] == 'completed' and status['completed_trials'] == 30 and len(status['results']) == 30
    assert read(out / 'checkpoint_restore_exact.json')['passed']
    for case in plan['cases']:
        row, value = audit_case(plan, model, out, case)
        row.update(model=LABEL, source='new calibrated-weight development trial, not formal')
        rows.append(row); observed[LABEL, case['case_id']] = value
    pairs = [paired(observed[control['mode'], case['case_id']], observed[LABEL, case['case_id']],
                    case, control['mode']) for control in old['models'] for case in plan['cases']]
    assert len(rows) == 90 and len(pairs) == 60
    labels = [m['mode'] for m in old['models']] + [LABEL]
    summary = []
    for label in labels:
        for group, key, value in GROUPS:
            selected = [r for r in rows if r['model'] == label and r[key] == value]
            successes = sum(r['success'] for r in selected)
            summary.append(dict(model=label, group=group, successes=successes, trials=len(selected),
                                success_rate=successes / len(selected)))
    differences = []
    for control in [m['mode'] for m in old['models']]:
        for group, key, value in GROUPS:
            selected = [p for p in pairs if p['control'] == control and p[key] == value]
            tasks = sorted({r['task_index'] for r in selected})
            by_task = np.asarray([np.mean([int(r['method_success']) - int(r['control_success'])
                for r in selected if r['task_index'] == task]) for task in tasks])
            config = frozen['descriptive_task_bootstrap']; rng = np.random.default_rng(config['seed'])
            boot = by_task[rng.integers(0, len(tasks), size=(config['samples'], len(tasks)))].mean(1) * 100
            differences.append(dict(control=control, group=group, cases=len(selected), tasks=len(tasks),
                difference_pp=float(np.mean([int(r['method_success']) - int(r['control_success']) for r in selected]) * 100),
                descriptive_task_percentile95_pp=np.quantile(boot, [.025, .975]).tolist(),
                gains=[r['case_id'] for r in selected if r['comparison'] == 'gain'],
                losses=[r['case_id'] for r in selected if r['comparison'] == 'loss']))
    proof = dict(status='completed_fixed_development_subset', checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        pipeline_sha256=frozen['identity_sha256'], evaluation_plan_sha256=plan['identity_sha256'],
        valid_new_trials=30, reused_reference_trials=60, comparison_pairs=60, unique_new_starts=30,
        accounting=accounting, actual_new_cohort_GPU_seconds=allocated,
        prior_completed_cohort_GPU_seconds=17944, combined_GPU_seconds=17944 + allocated,
        summary=summary, paired_differences=differences, actual_checkpoint_step=1000,
        inference_teacher=False, inference_auxiliary_hooks=False, formal_or_reserved=False, human_reviews=0,
        inference_peak_allocated_bytes=status['parent_policy_peak_allocated_bytes'],
        resident_neural_latency=status['neural_chunk_latency_seconds'],
        metadata_sha256={str(Path(r['metadata']).relative_to(ROOT)): sha(r['metadata']) for r in rows},
        scope='One trained seed; fixed exposed-development cases. Task intervals do not capture training-seed or unseen-perturbation uncertainty.')
    write_new(HERE / 'evidence/closedloop_summary.json', proof)
    write_csv(BASE / 'closedloop_by_case.csv', rows)
    write_csv(BASE / 'closedloop_paired_cases.csv', pairs)
    write_csv(BASE / 'closedloop_success_summary.csv', summary)
    lines = ['# Calibrated readout coefficient: actual fixed1000 development outcomes', '',
        '30 new rollouts and60 reused reference rollouts;60 paired comparisons use only30 unique new starts. All cases are exposed development, not full LIBERO-Plus or formal evaluation.', '',
        '|Model|Clean|OOD|Light|Background|Sensor|', '|---|---:|---:|---:|---:|---:|']
    for label in labels:
        cells = []
        for group, _, _ in GROUPS:
            r = next(r for r in summary if r['model'] == label and r['group'] == group)
            cells.append(f'{r["success_rate"]*100:.1f}% ({r["successes"]}/{r["trials"]})')
        lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    for d in differences:
        if d['group'] not in ['Clean', 'OOD']: continue
        lines += ['', f'Against {d["control"]}, {d["group"]}: difference {d["difference_pp"]:+.1f}pp; descriptive task interval {d["descriptive_task_percentile95_pp"]}.',
                  '- Gains: ' + (', '.join(d['gains']) or 'none'), '- Losses: ' + (', '.join(d['losses']) or 'none')]
    lines += ['', 'Pairs share the exact initial state/input and RNG rule. Subsequent physical trajectories naturally diverge. Real520-step failures are retained. All videos, including unchanged successes/failures, are in the per-case CSV. No human review or population-level significance is claimed.', '',
              'Both the original0.1 readout control and the calibrated model align moving clean-student targets. Equal initial H17 norm with the memory method does not equalize other gradients. Offline loss changes alone are not control improvement.', '',
              'Scheduler states: ' + ', '.join(a['job_id'] + ':' + a['state'] for a in accounting) + f'. New GPU seconds:{allocated}; prior completed cohort:17944. A TIMEOUT is not labelled a successfully terminated job even when every trial is valid.']
    (BASE / 'closedloop_report.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(status=proof['status'], new_trials=30, reused_trials=60, accounting=accounting)), flush=True)


if __name__ == '__main__':
    main()
