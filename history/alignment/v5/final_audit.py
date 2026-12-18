"""Final consistency/preservation checks; no model forward or training."""
from .common import *
import csv
import subprocess

def main():
    plan = verify()
    identity = dict(plan)
    expected_identity = identity.pop('identity_sha256')
    assert digest(identity) == expected_identity
    locked = json.loads((BASE/'source_lock.json').read_text())
    for path, expected in locked.items():
        assert sha(ROOT/path) == expected, ('Locked evaluator changed', path)
    for model in plan['models']:
        assert sha(ROOT/model['checkpoint']) == model['sha256']
    progress = json.loads((BASE/'evidence/progress.json').read_text())
    assert progress['final_v5_complete'] and progress['new_rollout_completed'] == 120
    assert progress['new_training_updates'] == 0
    assert progress['GPU_hours_allocated'] <= progress['GPU_hour_cap'] == 5
    assert all(r['state'] in ['COMPLETED', 'FAILED'] for r in progress['Slurm'].values())
    queue = subprocess.check_output(['squeue', '-u', 'researcher', '-h', '-o', '%i'], text=True)
    active_v5 = sorted(set(queue.split()) & set(progress['Slurm']))
    assert not active_v5, active_v5
    rows = list(csv.DictReader((BASE/'svam_closedloop_ablation.csv').open()))
    assert len(rows) == len({(r['mode'], r['case_id'], r['condition']) for r in rows}) == 120
    assert len({r['case_id'] for r in rows}) == 20
    assert all(r['plan_identity'] == expected_identity and r['pairing_verified'] == 'True' for r in rows)
    for row in rows:
        for field in ['metadata', 'video']:
            assert (ROOT/row[field]).stat().st_size > 0
    summary = json.loads((BASE/'closedloop_summary.json').read_text())
    assert summary['status'] == 'completed' and summary['rollouts'] == 120
    assert summary['same_initial_state_across_models_all20']
    assert summary['RNG_counter_cache_all_trials_verified']
    assert len(list(csv.DictReader((BASE/'closedloop_paired_changes.csv').open()))) == 80
    assert len(list(csv.DictReader((BASE/'model_response_comparison.csv').open()))) == 40
    assert len(list(csv.DictReader((BASE/'fusion_precision_native.csv').open()))) == 40
    points = list(csv.DictReader((BASE/'learning/svam_measured_points.csv').open()))
    assert len(points) == 106 and sum(r['split'] == 'validation' for r in points) == 53
    cpu = json.loads((BASE/'evidence/precision_CPU_reproduction.json').read_text())
    assert len(cpu['checks']) == 4 and cpu['unique_tensor_payloads'] == 3
    for check in cpu['checks']:
        assert check['FP32_add_CPU_equals_saved_GPU']
        assert sha(ROOT/check['tensor']) == check['tensor_sha256']
    infrastructure = json.loads((BASE/'evidence/structure_control_infrastructure_failure.json').read_text())
    assert infrastructure['policy_actions_in_failed_trial'] == 0
    assert infrastructure['completed_clean_trials_preserved'] == 30
    assert infrastructure['no_policy_failure_imputed']
    fix = json.loads((BASE/'evidence/proposed_capture_fix_check.json').read_text())
    assert fix['existing_file_recognized'] and not fix['applied_to_locked_evaluator']
    deliverables = ['README.md', 'learning_progress.md', 'method_fidelity.md',
                    'svam_closedloop_ablation.csv', 'v5_findings.md', 'course_report_draft.md',
                    'conditional_next_step.md', 'review_gallery/index.html']
    artifacts = {}
    for relative in deliverables:
        path = BASE/relative
        assert path.stat().st_size > 0
        artifacts[relative] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
    examples = json.loads((BASE/'review_gallery/fixed_examples.json').read_text())
    assert examples['status'] == 'completed' and len(examples['examples']) == 4
    assert len(json.loads((BASE/'review_gallery/manifest.json').read_text())['sources']) == 120
    write(BASE/'evidence/completion_source_manifest.json', {
        'created_UTC': utc(), 'scope': 'completion-time analysis/report source hashes; not a retroactive launch lock',
        'actual_launch_lock': 'alignment/v5/source_lock.json',
        'sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(BASE.glob('*.py'))}})
    verify()
    write(BASE/'evidence/final_audit.json', {
        'status': 'passed', 'created_UTC': utc(), 'plan_identity_sha256': expected_identity,
        'preserved_v3_v4_files_verified': len(plan['preserved_sha256']),
        'launch_locked_source_files_verified': len(locked), 'checkpoint_sha256_verified': 2,
        'valid_new_trials': 120, 'paired_intervention_responses': 80, 'native_precision_records': 40,
        'distillation_measured_train_points': 53, 'distillation_measured_validation_points': 53,
        'bounded_tensor_file_checks': 4, 'bounded_unique_tensor_payloads': 3,
        'GPU_hours_allocated_including_infrastructure_failure': progress['GPU_hours_allocated'],
        'active_or_pending_v5_jobs': active_v5, 'new_training_updates': 0,
        'conditional_decoder_continuation': 'planned, NOT RUN', 'human_annotations': 0,
        'v3_final_reruns': 0, 'deliverables': artifacts,
        'limits': ['one-seed exposed-development intervention; not a new final test',
                   'time reversal also has a context-permutation/RMS-amplitude limitation',
                   'first smoke raw tensor unavailable after auxiliary capture overwrite; statistics/videos/actions intact',
                   'full action-head training sufficiency remains unresolved']})
    print('Passed: immutable evidence, source/checkpoint hashes, 120 trial artifacts, measured curves, budget and deliverables')

if __name__ == '__main__':
    main()
