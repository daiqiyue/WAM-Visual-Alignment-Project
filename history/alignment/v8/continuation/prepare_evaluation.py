"""CPU-only completion/source/budget gate for the fixed4000-step control cohort."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

BASE = Path(__file__).resolve().parent
PARENT = BASE.parent
ROOT = BASE.parents[2]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def wall_seconds(value):
    days = 0
    if '-' in value:
        prefix, value = value.split('-', 1)
        days = int(prefix)
    h, m, s = map(int, value.split(':'))
    return days * 86400 + h * 3600 + m * 60 + s


def reject(reason, **details):
    write(BASE / 'evidence/evaluation_gate.json', dict(decision='not_submitted', reason=reason, **details))
    print(json.dumps(dict(decision='not_submitted', reason=reason)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--submit-prepared', action='store_true',
                        help='Explicit recovery only after inspecting any uncertain prior submission')
    args = parser.parse_args()
    target = BASE / 'evidence/control4000_plan.json'
    gate_path = BASE / 'evidence/evaluation_gate.json'
    if target.exists() and not args.submit_prepared:
        print(json.dumps(dict(decision='existing_protocol_no_duplicate_submission', gate=read(gate_path) if gate_path.exists() else None)))
        return
    preflight_path = BASE / 'evidence/entry_preflight.json'
    if not preflight_path.exists() or read(preflight_path)['status'] != 'passed':
        reject('CPU_entry_preflight_not_passed')
        return
    assert read(preflight_path)['source_sha256'] == sha(BASE / 'preflight.py')
    training = read(PARENT / 'evidence/continuation4000_plan.json')
    assert digest({k: v for k, v in training.items() if k != 'identity_sha256'}) == training['identity_sha256']
    for name, expected in training['sources'].items():
        assert sha(ROOT / name) == expected, name
    split = read(ROOT / 'dataset_split_v3.json')
    old_coverage_evidence = read(PARENT / 'evidence/temporal_training_coverage.json')
    assert sha(ROOT / 'dataset_split_v3.json') == old_coverage_evidence['source_hashes']['dataset_split_v3.json']
    eligible_train = {e['episode_index'] for e in split['episodes'] if e['split'] == 'train' and e['length'] >= 9}
    eligible_validation = {e['episode_index'] for e in split['episodes'] if e['split'] == 'validation'}
    for record in read(BASE / 'evidence/verified_helper_adaptations.json')['records']:
        original = ROOT / record['source']
        destination = ROOT / record['target']
        assert sha(original) == record['source_sha256'] and sha(destination) == record['target_sha256']
        text = original.read_text()
        for replacement in record['replacements']:
            assert replacement['from'] in text
            text = text.replace(replacement['from'], replacement['to'])
        assert text == destination.read_text()
    job_record = read(PARENT / 'evidence/continuation4000_jobs.json')
    job = job_record['full_training_job']
    assert job.isdigit()
    response = subprocess.run(['scontrol', 'show', 'job', '-o', job], capture_output=True,
                              text=True, timeout=20, check=True)
    fields = dict(v.split('=', 1) for v in response.stdout.split() if '=' in v)
    accounting = dict(job_id=job, state=fields['JobState'], exit_code=fields['ExitCode'],
                      allocated_GPU_seconds=wall_seconds(fields['RunTime']), restarts=int(fields['Restarts']))
    write(BASE / 'evidence/training_accounting.json', accounting)
    if accounting['state'] not in ['COMPLETED', 'TIMEOUT'] or accounting['restarts'] != 0:
        reject('training_scheduler_state_requires_inspection', accounting=accounting)
        return
    requested_eval = training['GPU_caps_seconds']['evaluation']
    maximum_total = 604 + accounting['allocated_GPU_seconds'] + requested_eval
    if maximum_total > 18000:
        reject('actual_training_plus_fixed_evaluation_exceeds_incremental_budget', maximum_GPU_seconds=maximum_total)
        return
    for mode in training['modes']:
        out = PARENT / 'outputs' / training['label'] / mode / 'seed0'
        status = read(out / 'status.json') if (out / 'status.json').exists() else None
        if not (status and status['status'] == 'completed' and status['updates_completed'] == 4000
                and status['resume_test']['passed'] and status['inference_test']['exact_repeat']):
            reject('training_component_incomplete_or_failed', mode=mode, status=status)
            return
    # CPU tensor checks occur only after actual terminal training and status checks.
    import torch
    torch.set_num_threads(1)
    models = []
    sample_sequences = []
    audits = []
    initializations = []
    prefix_fields = ['step', 'sample', 'task_index', 'episode_index', 'action_loss',
                     'clean_action_loss', 'augmented_action_loss', 'alignment_loss',
                     'video_loss', 'alignment_weight', 'grad_norm']
    for mode in training['modes']:
        out = PARENT / 'outputs' / training['label'] / mode / 'seed0'
        status = read(out / 'status.json')
        assert status['resume_test']['parameter_max_abs_difference'] == 0
        assert status['inference_test']['shape'] == [8, 7]
        assert status['inference_test']['routing'] == list(range(8)) * 4
        initialization = read(out / 'initialization.json')
        initializations.append(initialization['initial_action_and_bridge_sha256'])
        contract = read(out / 'continuation_contract.json')
        assert contract['plan_sha256'] == training['identity_sha256'] and contract['initial_step'] == 2000
        assert read(out / 'protocol.json')['split_sha256'] == split['identity_sha256']
        for name, expected in training['sources'].items():
            assert sha(out / 'source_snapshot_continuation' / name) == expected
        rows = [json.loads(line) for line in (out / 'updates.jsonl').read_text().splitlines()]
        assert [r['step'] for r in rows] == list(range(2001, 4001))
        assert all(r['alignment_weight'] == (0 if mode == 'augmentation_only' else .1) for r in rows)
        assert all(math.isfinite(r[k]) for r in rows for k in ['action_loss', 'alignment_loss', 'grad_norm'])
        first = rows[0]['diagnostics']
        assert first['future_initial_noise_exact'] and first['target_detached']
        assert first['mapping']['GT_future_in_condition'] is False
        smoke = PARENT / 'outputs' / training['smoke_label'] / mode / 'seed0'
        prefix = [json.loads(line) for line in (smoke / 'updates.jsonl').read_text().splitlines()]
        assert len(prefix) == 16
        for expected, actual in zip(prefix, rows[:16]):
            for key in prefix_fields:
                assert actual[key] == expected[key], (mode, key, actual['step'], actual[key], expected[key])
        sample_sequences.append([r['sample'] for r in rows])
        locked = out / 'step_04000_locked.pt'
        payload = torch.load(locked, map_location='cpu', weights_only=False)
        assert payload['step'] == 4000 and payload['initialization'] == initialization
        assert all(torch.isfinite(value).all() for value in payload['parameters'].values())
        assert all(torch.isfinite(value).all() for state in payload['optimizer']['state'].values()
                   for value in state.values() if isinstance(value, torch.Tensor))
        inherited = read(out / 'inherited_measurements/coverage.json')
        assert set(payload['coverage']['windows']) == set(inherited['windows']) | set(sample_sequences[-1])
        assert set(payload['coverage']['episodes']) == eligible_train
        assert not (set(payload['coverage']['episodes']) & eligible_validation)
        validation = read(out / 'validation_04000.json')
        assert validation['windows'] == 20 and validation['episodes'] == 10
        assert all(math.isfinite(validation[k]) for k in ['mean_action_loss', 'mean_augmented_action_loss', 'mean_alignment_loss'])
        models.append(dict(mode=mode, training_seed=0, step=4000, checkpoint=str(locked),
                           shared_checkpoint=str(locked.resolve()), sha256=sha(locked)))
        audits.append(dict(mode=mode, new_updates=2000, payload_step=4000, prefix16_exact=True,
                           coverage=payload['coverage'], validation=validation,
                           component_restore_and_inference_passed=True))
        del payload
    assert sample_sequences[0] == sample_sequences[1] and len(set(initializations)) == 1
    old = read(PARENT / 'evidence/control2000_plan.json')
    assert training['conditional_development_cases'] == old['cases'] and len(old['cases']) == 40
    assert not any(c['spec'].get('init_state_id', 0) in [7, 8] for c in old['cases'])
    names = ['evaluate.py', 'analyze_control.py', 'evaluate.sbatch', 'report_evaluation.sbatch',
             'prepare_evaluation.py', 'prepare_evaluation.sbatch', 'compare_stages.py',
             'preflight.py', 'preflight.sbatch']
    sources = dict(training['sources'])
    sources.update({str((BASE / name).relative_to(ROOT)): sha(BASE / name) for name in names})
    plan = dict(models=models, cases=old['cases'], trials_per_model=40, max_new_rollouts=80,
                sources=sources, max_GPU_seconds=requested_eval,
                role='4000-step single-seed exposed development; not v3 final, heldout, or full LIBERO-Plus',
                training_plan_sha256=training['identity_sha256'], valid_policy_failures_never_rerun=True,
                cumulative_incremental_GPU_seconds_max=maximum_total)
    plan['identity_sha256'] = digest(plan)
    write(BASE / 'evidence/completed_training_audit.json', dict(status='completed', accounting=accounting,
          shared_prefix_sampling=True, common_initial_head=True, audits=audits, new_rollouts=0,
          common_initial_head_sha256=initializations[0],
          enclosing_TIMEOUT_not_relabelled=accounting['state'] == 'TIMEOUT'))
    if target.exists():
        assert read(target) == plan
        previous = read(gate_path) if gate_path.exists() else {}
        if previous.get('job_id'):
            print(json.dumps(dict(decision='already_submitted', job_id=previous['job_id'])))
            return
        active = subprocess.run(['squeue', '-u', str(os.getuid()), '-h', '-o', '%i|%k'],
                                check=True, capture_output=True, text=True, timeout=20).stdout.splitlines()
        matches = [r.split('|')[0] for r in active if r.partition('|')[2] == plan['identity_sha256']]
        assert len(matches) <= 1
        if matches:
            write(gate_path, dict(decision='adopted_existing_identical_submission', job_id=matches[0], plan_sha256=plan['identity_sha256']))
            return
    else:
        write(target, plan)
    write(gate_path, dict(decision='prepared_submission_pending', plan_sha256=plan['identity_sha256']))
    response = subprocess.run(['sbatch', '--parsable', '--comment=' + plan['identity_sha256'],
                               str(BASE / 'evaluate.sbatch')], cwd=ROOT, capture_output=True,
                              text=True, check=True, timeout=30)
    evaluate_job = response.stdout.strip().split(';')[0]
    assert evaluate_job.isdigit()
    record = dict(decision='submitted_not_completed', job_id=evaluate_job,
                  max_GPU_seconds=requested_eval, new_rollouts_cap=80, plan_sha256=plan['identity_sha256'])
    write(gate_path, record)
    response = subprocess.run(['sbatch', '--parsable', '--dependency=afterany:' + evaluate_job,
                               str(BASE / 'report_evaluation.sbatch')], cwd=ROOT,
                              capture_output=True, text=True, check=True, timeout=30)
    record['CPU_summary_job'] = response.stdout.strip().split(';')[0]
    write(gate_path, record)
    print(json.dumps(record))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write(BASE / 'evidence/gate_error.json', dict(status='failed_CPU_gate', error=repr(error), new_rollouts_from_gate=0))
        raise
