"""Apply the already frozen development rule; never submit GPU work."""
import argparse
import collections
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
BASE = HERE.parents[1]
EVAL = BASE / 'evaluation'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def load_plan():
    plan = read(HERE / 'plan.json')
    core = {k: v for k, v in plan.items() if k != 'identity_sha256'}
    assert hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest() == plan['identity_sha256']
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    frozen = read(EVAL / 'source_plan.json')
    assert frozen['development_replication_trigger'] == plan['replication_trigger']
    return plan


def boolean(value):
    assert value in ['True', 'False'], value
    return value == 'True'


def priority(net, positive_tasks, clean, control_clean, rule):
    return (net >= rule['minimum_net_OOD_gains']
            and positive_tasks >= rule['minimum_net_positive_tasks']
            and clean >= control_clean)


def summarize(pairs, plan):
    assert len(pairs) == 40 and {r['case_id'] for r in pairs} == set(plan['case_ids'])
    assert all(boolean(r['initial_physics_exact']) and boolean(r['initial_input_exact']) for r in pairs)
    clean = [r for r in pairs if r['suite'] == 'clean']
    ood = [r for r in pairs if r['suite'] == 'plus']
    assert len(clean) == 10 and len(ood) == 30
    assert collections.Counter(int(r['task_index']) for r in clean) == {i: 1 for i in range(10)}
    assert collections.Counter(int(r['task_index']) for r in ood) == {i: 3 for i in range(10)}
    gains, losses = [], []
    deltas = {i: 0 for i in range(10)}
    for r in pairs:
        a, b = boolean(r['control_success']), boolean(r['method_success'])
        expected = 'gain' if b and not a else 'loss' if a and not b else 'both_success' if a else 'both_failure'
        assert r['comparison'] == expected
        if r['suite'] == 'plus':
            deltas[int(r['task_index'])] += int(b) - int(a)
            if expected == 'gain': gains.append(r['case_id'])
            if expected == 'loss': losses.append(r['case_id'])
    cclean = sum(boolean(r['control_success']) for r in clean)
    mclean = sum(boolean(r['method_success']) for r in clean)
    cood = sum(boolean(r['control_success']) for r in ood)
    mood = sum(boolean(r['method_success']) for r in ood)
    net = mood - cood
    positive = [t for t, d in deltas.items() if d > 0]
    assert net == sum(deltas.values()) == len(gains) - len(losses)
    return dict(control_clean=cclean, method_clean=mclean, clean_trials=10,
                control_OOD=cood, method_OOD=mood, OOD_trials=30,
                net_OOD_gains=net, OOD_gains=gains, OOD_losses=losses,
                task_net_OOD_gains=deltas, net_positive_tasks=positive,
                replication_priority_met=priority(net, len(positive), mclean, cclean,
                                                  plan['replication_trigger']))


def preflight(plan):
    old = [r for r in rows(ROOT / 'alignment/v19/evaluation/paired_cases.csv')
           if r['comparison_factor'] == 'lower_weight_vs_no_Theia']
    negative = summarize(old, plan)
    assert negative['method_clean'] == 10 and negative['method_OOD'] == 17
    assert negative['control_clean'] == 9 and negative['control_OOD'] == 21
    assert negative['net_OOD_gains'] == -4 and not negative['replication_priority_met']
    retained = read(ROOT / 'alignment/v19/next_decision.json')
    assert set(negative['OOD_losses']) == set(retained['losses']) and not negative['OOD_gains']
    memory = summarize(rows(ROOT / 'alignment/v16/evaluation/paired_cases.csv'), plan)
    assert memory['method_OOD'] == 21 and memory['control_OOD'] == 18
    assert memory['method_clean'] == 9 and memory['control_clean'] == 10
    assert not memory['replication_priority_met']  # Preserve the clean regression guard.
    rule = plan['replication_trigger']
    # Predicate boundaries only: these four tuples are not measured rollout results.
    assert priority(3, 2, 9, 9, rule)
    assert not priority(2, 2, 9, 9, rule)
    assert not priority(3, 1, 9, 9, rule)
    assert not priority(3, 2, 8, 9, rule)
    proof = dict(passed=True, checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 plan_sha256=plan['identity_sha256'], actual_historical_pairs_read=80,
                 actual_v19_negative_comparison=negative,
                 actual_v16_clean_regression_comparison=memory,
                 predicate_only_synthetic_boundary_checks=4,
                 synthetic_checks_are_performance_measurements=False,
                 new_GPU_jobs=0, new_rollouts=0, new_v20_outcomes_read=False)
    with (HERE / 'CPU_preflight.json').open('x') as stream:
        stream.write(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof, indent=2))


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    plan = load_plan()
    if args.preflight:
        preflight(plan)
        return
    assert os.environ.get('SLURM_JOB_ID')
    assert read(HERE / 'CPU_preflight.json')['passed']
    result = read(EVAL / 'summary.json')
    assert result['status'] == 'completed40_new_plus40_reused_exposed_development'
    assert result['training_plan_sha256'] == plan['training_plan_sha256']
    assert result['evaluation_source_sha256'] == plan['evaluation_source_sha256']
    assert result['new_valid_trials'] == result['reused_valid_trials'] == 40
    assert result['valid_infrastructure_errors'] == 0 and not result['formal_or_reserved']
    accounting = subprocess.check_output([
        'sacct', '-n', '-P', '-j', result['CPU_job'], '--format=JobID,State,ExitCode'], text=True)
    job = next(line.split('|') for line in accounting.splitlines() if line.split('|')[0] == result['CPU_job'])
    assert job[1] == 'COMPLETED' and job[2] == '0:0'
    pairs = rows(EVAL / 'paired_cases.csv')
    assert all(r['control'] == 'moving_Memory' and r['method'] == 'fixed_C0_Memory' for r in pairs)
    decision = summarize(pairs, plan)
    assert decision['control_clean'] == 9 and decision['control_OOD'] == 21
    rates = {(r['setting'], r['group']): r for r in result['summary']}
    for setting, prefix in [('moving_Memory', 'control'), ('fixed_C0_Memory', 'method')]:
        assert rates[setting, 'Clean']['successes'] == decision[prefix + '_clean']
        assert rates[setting, 'OOD']['successes'] == decision[prefix + '_OOD']
    decision.update(
        state='completed_predeclared_priority_decision_not_goal_completion',
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        CPU_job=os.environ['SLURM_JOB_ID'], policy_sha256=plan['identity_sha256'],
        report_sha256=sha(EVAL / 'summary.json'), paired_cases_sha256=sha(EVAL / 'paired_cases.csv'),
        actual_report_CPU_job=result['CPU_job'], actual_report_CPU_state='COMPLETED',
        selected_next_action=('prioritize_locked_fixed_C0_seed1_seed2_replication_after_source_and_restore_gates'
                              if decision['replication_priority_met'] else
                              'diagnose_existing_curves_and_all40_videos_before_selecting_one_next_controlled_change'),
        new_training_submitted=False, new_GPU_jobs=0, new_rollouts=0,
        reserved140='not_run', goal_completion_proven=False,
        limits='Exposed development priority rule, not significance, convergence or completion. '
               'No automatic training extension, teacher/head/LR change, or reserved evaluation.')
    with (HERE / 'next_decision.json').open('x') as stream:
        stream.write(json.dumps(decision, indent=2) + '\n')
    print(json.dumps(decision, indent=2))


if __name__ == '__main__':
    main()
