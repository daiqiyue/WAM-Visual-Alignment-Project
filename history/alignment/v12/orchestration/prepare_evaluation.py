"""Terminal2000, exact restore, finite CPU checkpoint, sample order, then evaluate."""
import argparse
import json
from pathlib import Path
import subprocess
from v12.launch import BASE, ROOT, gate, sha, digest


def read(path): return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--submit', action='store_true'); args = parser.parse_args()
    training = gate('full'); admission = read(BASE / 'evidence/pilot_admission.json')
    pipeline_path = BASE / 'evidence/evaluation_pipeline_plan.json'
    pipeline = read(pipeline_path)
    assert pipeline['status'] == 'locked_pipeline_before_new_rollout'
    assert pipeline['admission_sha256'] == sha(BASE / 'evidence/pilot_admission.json')
    for name, expected in pipeline['source_sha256'].items(): assert sha(ROOT / name) == expected, name
    job = read(BASE / 'evidence/full_job.json')['job_id']
    raw = subprocess.run(['sacct', '-j', job, '-X', '-nP', '--format=JobIDRaw,State,ElapsedRaw,ExitCode'], capture_output=True, text=True, check=True, timeout=20).stdout
    record = next(line.split('|') for line in raw.splitlines() if line.startswith(job + '|'))
    assert record[1] == 'COMPLETED' and record[3] == '0:0', record
    actual = int(record[2]); assert actual <= training['GPU_caps_seconds']['training']
    out = BASE / 'outputs' / training['labels']['full'] / 'action_readout_consistency/seed0'
    state = read(out / 'status.json')
    assert state['status'] == 'completed' and state['job_id'] == job and state['updates_completed'] == 2000
    assert state['resume_test']['passed'] and state['resume_test']['parameter_max_abs_difference'] == 0
    assert state['inference_test']['exact_repeat'] and state['inference_test']['routing'] == list(range(8)) * 4
    assert read(out / 'restore_loss_checks.json')['same_augmentation_and_all_losses']
    assert read(out / 'initial_parity.json')['passed']
    for name, expected in training['sources'].items(): assert sha(out / 'source_snapshot_complete' / name) == expected, name
    rows = [json.loads(s) for s in (out / 'updates.jsonl').read_text().splitlines()]
    reference = [json.loads(s) for s in (ROOT / training['control_reference']['updates']).read_text().splitlines()]
    assert [r['step'] for r in rows] == list(range(1, 2001))
    assert all(all(a[k] == b[k] for k in ['sample', 'task_index', 'episode_index']) and (a['video_loss'] is None) == (b['video_loss'] is None)
               for a, b in zip(rows, reference))
    check = rows[0]['diagnostics']
    assert check['clean_target_detached'] and check['same_noisy_action_input_and_time'] and check['future_initial_noise_exact']
    assert check['auxiliary_native_action_LoRA_nonzero'] and check['auxiliary_only_video_LoRA_nonzero']
    import torch
    torch.set_num_threads(1); assert not torch.cuda.is_initialized()
    checkpoint = out / 'step_02000_locked.pt'
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert payload['step'] == 2000 and payload['initialization'] == read(out / 'initialization.json')
    assert payload['initialization']['mode'] == 'action_readout_consistency'
    assert all(torch.isfinite(p).all() for p in payload['parameters'].values())
    assert len(payload['coverage']['episodes']) == 308
    assert not torch.cuda.is_initialized()
    cap = admission['evaluation_GPU_cap_seconds']
    maximum = training['prior_cohort_GPU_seconds'] + admission['actual_smoke_GPU_seconds'] + actual + cap
    assert maximum <= 18000
    cases = admission['selected_cases']; count = admission['evaluation_cases']
    assert len(cases) == count in [30, 40]
    assert cases == (training['evaluation_cases'] if count == 40 else training['evaluation_fallback30'])
    evaluation = BASE / 'evaluation'; (evaluation / 'evidence').mkdir(parents=True, exist_ok=True)
    target = evaluation / 'evidence/control2000_plan.json'; assert not target.exists()
    sources = dict(training['sources'])
    sources.update(pipeline['source_sha256'])
    sources['alignment/v7/evaluate.py'] = sha(ROOT / 'alignment/v7/evaluate.py')
    evidence = [out / name for name in ['status.json', 'initial_parity.json', 'restore_loss_checks.json', 'protocol.json']]
    evidence += [BASE / 'evidence/pilot_admission.json', BASE / 'evidence/smoke_plan.json', pipeline_path]
    plan = dict(models=[dict(mode='action_readout_consistency', training_seed=0, step=2000,
        checkpoint=str(checkpoint), shared_checkpoint=str(checkpoint.resolve()), sha256=sha(checkpoint))],
        cases=cases, trials_per_model=count, max_new_rollouts=count, max_GPU_seconds=cap,
        sources=sources, evidence_sha256={str(p.relative_to(ROOT)): sha(p) for p in evidence},
        training_plan_sha256=training['identity_sha256'], maximum_cohort_GPU_seconds=maximum,
        training_accounting=raw, training_GPU_seconds=actual, prior_cohort_GPU_seconds=training['prior_cohort_GPU_seconds'],
        actual_smoke_GPU_seconds=admission['actual_smoke_GPU_seconds'],
        role='single-seed exposed-development subset, not formal/full LIBERO-Plus',
        valid_policy_failures_never_rerun=True, inherited_model_weights=False,
        CPU_finite_checkpoint_and_restore_check=True, controls='reuse v8 matching2000 cases only')
    plan['identity_sha256'] = digest(plan)
    target.write_text(json.dumps(plan, indent=2) + '\n')
    if args.submit:
        handle_path = BASE / 'evidence/evaluation_job.json'; assert not handle_path.exists()
        reply = subprocess.run(['sbatch', '--parsable', '--time=' + ('00:28:00' if count == 40 else '00:22:00'), str(evaluation / 'evaluate.sbatch')], capture_output=True, text=True, check=True, timeout=20).stdout.strip()
        handle = reply.split(';')[0]; assert handle.isdigit()
        record = dict(job_id=handle, state='submitted_not_completed', plan_sha256=plan['identity_sha256'], max_new_rollouts=count)
        handle_path.write_text(json.dumps(record, indent=2) + '\n')
        reply = subprocess.run(['sbatch', '--parsable', '--dependency=afterany:' + handle, str(BASE / 'orchestration/report_evaluation.sbatch')], capture_output=True, text=True, check=True, timeout=20).stdout.strip()
        record['CPU_summary_job'] = reply.split(';')[0]
        handle_path.write_text(json.dumps(record, indent=2) + '\n')
        print(json.dumps(record), flush=True)
    else:
        print(json.dumps(dict(locked_cases=count, submitted=False, maximum_GPU_seconds=maximum)), flush=True)


if __name__ == '__main__': main()
