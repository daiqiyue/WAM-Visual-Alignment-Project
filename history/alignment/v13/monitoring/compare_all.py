"""Join four matched1000 policies without duplicating reference rollouts."""
import datetime
import json
from pathlib import Path
import numpy as np
from v13.orchestration.common import ROOT, BASE, HERE, read, sha, digest, verify_plan, write_new
from v13.orchestration.audit import audit_case, paired, references, write_csv

OUT = BASE / 'matched_comparison'
LABEL = 'calibrated_readout'


def main():
    protocol = read(OUT / 'protocol.json')
    for path, expected in protocol['source_sha256'].items(): assert sha(ROOT / path) == expected
    old, rows, observed = references()
    null_base = BASE / 'augmentation_reference'
    null_plan = verify_plan(null_base / 'evidence/reference_plan.json')
    null_summary = read(null_base / 'evidence/closedloop_summary.json')
    assert null_summary['valid_new_reference_trials'] == 30 and null_summary['new_training_updates'] == 0
    candidate_plan = verify_plan(HERE / 'evidence/evaluation_plan.json')
    candidate_summary = read(HERE / 'evidence/closedloop_summary.json')
    assert candidate_summary['valid_new_trials'] == 30 and candidate_summary['reused_reference_trials'] == 60
    assert old['cases'] == null_plan['cases'] == candidate_plan['cases']
    assert digest(old['cases']) == protocol['case_list_sha256']
    specs = [('augmentation_only', null_plan, null_plan['models'][0],
              null_base / 'outputs/reference1000_attempt0/augmentation_only/seed0'),
             (LABEL, candidate_plan, candidate_plan['models'][0],
              BASE / 'outputs/control1000_attempt0/action_readout_consistency/seed0')]
    for label, plan, model, folder in specs:
        assert model['step'] == 1000 and read(folder / 'status.json')['status'] == 'completed'
        assert read(folder / 'checkpoint_restore_exact.json')['passed']
        for case in plan['cases']:
            row, data = audit_case(plan, model, folder, case)
            row.update(model=label, source='new null-reference rollout' if label == 'augmentation_only' else 'new calibrated-candidate rollout')
            rows.append(row); observed[label, case['case_id']] = data
    assert len(rows) == 120 and len({r['metadata'] for r in rows}) == 120
    assert len({(r['checkpoint_sha256'], r['case_id']) for r in rows}) == 120
    labels = ['augmentation_only', 'memory_consistency', 'action_readout_consistency', LABEL]
    controls = labels[:-1]
    pairs = [dict(paired(observed[c, case['case_id']], observed[LABEL, case['case_id']], case, c), method=LABEL)
             for c in controls for case in old['cases']]
    assert len(pairs) == 90  # Thirty candidate starts, each compared with three references.
    groups = [('Clean', 'suite', 'clean'), ('OOD', 'suite', 'plus'), ('Light', 'category', 'Light Conditions'),
              ('Background', 'category', 'Background Textures'), ('Sensor', 'category', 'Sensor Noise')]
    summary, comparisons = [], []
    for label in labels:
        for group, key, value in groups:
            selected = [r for r in rows if r['model'] == label and r[key] == value]
            successes = sum(r['success'] for r in selected)
            summary.append(dict(model=label, group=group, successes=successes, trials=len(selected), rate=successes / len(selected)))
    for control in controls:
        for group, key, value in groups:
            selected = [p for p in pairs if p['control'] == control and p[key] == value]
            tasks = sorted({p['task_index'] for p in selected})
            by_task = np.asarray([np.mean([int(p['method_success']) - int(p['control_success'])
                for p in selected if p['task_index'] == task]) for task in tasks])
            rng = np.random.default_rng(protocol['bootstrap_seed'])
            boot = by_task[rng.integers(0, len(tasks), size=(protocol['bootstrap_resamples'], len(tasks)))].mean(1) * 100
            comparisons.append(dict(control=control, group=group, cases=len(selected), task_clusters=len(tasks),
                difference_pp=float(np.mean([int(p['method_success']) - int(p['control_success']) for p in selected]) * 100),
                descriptive_task_percentile95_pp=np.quantile(boot, [.025, .975]).tolist(),
                gains=[p['case_id'] for p in selected if p['comparison'] == 'gain'],
                losses=[p['case_id'] for p in selected if p['comparison'] == 'loss']))
    main_cost = candidate_summary['actual_new_cohort_GPU_seconds']
    null_cost = null_summary['allocated_GPU_seconds']
    proof = dict(status='completed_four_policy_matched_development_audit',
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), all_checkpoints_step=1000,
        actual_new_candidate_trials=30, actual_new_null_reference_trials=30, reused_old_trials=60,
        unique_model_case_trials=120, paired_comparisons=90, unique_candidate_starts=30,
        summary=summary, comparisons=comparisons, no_duplicated_metadata=True,
        candidate_cohort_GPU_seconds=main_cost, additional_null_reference_GPU_seconds=null_cost,
        combined_incremental_GPU_seconds=main_cost + null_cost, historical_cohort_GPU_seconds=17944,
        scope='one seed, exposed development subset, not complete LIBERO-Plus; no training-seed/unseen-perturbation uncertainty in task intervals',
        formal_or_reserved=False, human_reviews=0,
        metadata_sha256={str(Path(r['metadata']).relative_to(ROOT)): sha(r['metadata']) for r in rows})
    write_new(OUT / 'summary.json', proof)
    write_csv(OUT / 'by_case.csv', rows); write_csv(OUT / 'paired_cases.csv', pairs); write_csv(OUT / 'success_rates.csv', summary)
    lines = ['# Four matched1000 policies: complete development comparison', '',
        '120 unique model/case evaluations:60 newly evaluated and60 reused.90 paired comparisons share30 candidate starts; they are not90 independent new trials.', '',
        '|Model|Clean|OOD|Light|Background|Sensor|', '|---|---:|---:|---:|---:|---:|']
    for label in labels:
        cells = []
        for group, _, _ in groups:
            r = next(r for r in summary if r['model'] == label and r['group'] == group)
            cells.append(f'{r["rate"]*100:.1f}% ({r["successes"]}/{r["trials"]})')
        lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    for c in comparisons:
        if c['group'] not in ['Clean', 'OOD']: continue
        lines += ['', f'Calibrated vs {c["control"]}, {c["group"]}: {c["difference_pp"]:+.1f} pp; descriptive task interval {c["descriptive_task_percentile95_pp"]}.',
            '- Gains: ' + (', '.join(c['gains']) or 'none'), '- Losses: ' + (', '.join(c['losses']) or 'none')]
    lines += ['', 'The augmentation-only comparison asks about alignment beyond data augmentation. Original-readout0.1 versus calibrated-readout asks about the coefficient. Moving targets, different gradient routes, one seed and exposed cases still limit causal/general robustness claims. Initial state/input and RNG rules match; later physical trajectories naturally diverge.', '',
        'All true520-step failures, unchanged cases and both outcome directions remain in by_case.csv with video paths. Scheduler statuses and actual costs remain in the two original summaries; no human semantic review is claimed.', '',
        f'Incremental allocation: candidate cohort{main_cost}s + null-reference evaluation{null_cost}s = {main_cost + null_cost}s. Prior cohort17944s is separate; none is labelled the whole-project total.']
    (OUT / 'report.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(status=proof['status'], unique_model_case_trials=120, new_trials=60, reused_trials=60)), flush=True)


if __name__ == '__main__': main()
