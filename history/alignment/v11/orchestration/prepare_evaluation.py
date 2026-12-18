"""Only terminal, recovered, finite full2000 training may launch forty trials."""
import argparse
import json
from pathlib import Path
import subprocess
from v11.launch import gate, sha, digest

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    pipeline_path = BASE / 'evidence/evaluation_pipeline_preflight.json'
    pipeline = json.loads(pipeline_path.read_text())
    assert pipeline['status'] == 'passed_actual_control80_and_real_log_plotting'
    for relative, expected in pipeline['source_sha256'].items(): assert sha(ROOT / relative) == expected, relative
    for relative, expected in pipeline['evidence_sha256'].items(): assert sha(ROOT / relative) == expected, relative
    training = gate('full')
    job = json.loads((BASE / 'evidence/full_job.json').read_text())['job_id']
    raw = subprocess.run(['sacct', '-j', job, '-X', '-nP', '--format=JobIDRaw,State,ElapsedRaw,ExitCode'],
                         capture_output=True, text=True, check=True, timeout=20).stdout
    row = next(line.split('|') for line in raw.splitlines() if line.startswith(job + '|'))
    assert row[1] == 'COMPLETED' and row[3] == '0:0', row
    assert int(row[2]) <= training['GPU_caps_seconds']['training']
    out = BASE / 'outputs' / training['labels']['full'] / 'teacher_anchored/seed0'
    state = json.loads((out / 'status.json').read_text())
    assert state['status'] == 'completed' and state['job_id'] == job and state['updates_completed'] == 2000
    assert state['resume_test']['passed'] and state['resume_test']['parameter_max_abs_difference'] == 0
    assert state['inference_test']['exact_repeat'] and state['inference_test']['routing'] == list(range(8)) * 4
    assert json.loads((out / 'initial_parity.json').read_text())['passed']
    assert json.loads((out / 'restore_loss_checks.json').read_text())['same_augmentation_and_all_losses']
    for name, expected in training['sources'].items(): assert sha(out / 'source_snapshot_complete' / name) == expected, name
    updates = [json.loads(s) for s in (out / 'updates.jsonl').read_text().splitlines()]
    reference = [json.loads(s) for s in (ROOT / training['control_reference']['updates']).read_text().splitlines()]
    assert [r['step'] for r in updates] == list(range(1, 2001))
    assert all(all(a[k] == b[k] for k in ['sample', 'task_index', 'episode_index']) and
               (a['video_loss'] is None) == (b['video_loss'] is None) for a, b in zip(updates, reference))
    checks = updates[0]['diagnostics']
    assert checks['teacher_target_detached'] and checks['teacher_frozen'] and checks['future_initial_noise_exact']
    assert checks['teacher_only_video_LoRA_nonzero_parameters']
    import torch
    assert not torch.cuda.is_initialized()
    checkpoint = out / 'step_02000_locked.pt'
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert payload['step'] == 2000
    initialization = payload['initialization']
    assert initialization['teacher_alignment_layer'] == 17 and initialization['mode'] == 'teacher_anchored'
    assert initialization == json.loads((out / 'initialization.json').read_text())
    assert all(torch.isfinite(p).all() for p in payload['parameters'].values())
    assert not torch.cuda.is_initialized()
    admission = json.loads((BASE / 'evidence/pilot_admission.json').read_text())
    maximum = 4885 + admission['actual_smoke_GPU_seconds'] + int(row[2]) + 3600
    assert maximum <= 18000
    evaluation = BASE / 'evaluation'; target = evaluation / 'evidence/control2000_plan.json'
    assert not target.exists(), 'Preserve locked evaluation, job handle and completed policy failures'
    sources = dict(training['sources']); sources.update(pipeline['source_sha256'])
    evidence = [out / name for name in ['status.json', 'initial_parity.json', 'restore_loss_checks.json', 'protocol.json']]
    evidence += [BASE / 'evidence/pilot_admission.json', BASE / 'evidence/smoke_plan.json', pipeline_path]
    cases = training['evaluation_cases']; assert len(cases) == 40
    plan = dict(models=[dict(mode='teacher_anchored', training_seed=0, step=2000,
        checkpoint=str(checkpoint), shared_checkpoint=str(checkpoint.resolve()), sha256=sha(checkpoint))],
        cases=cases, trials_per_model=40, max_new_rollouts=40, sources=sources,
        evidence_sha256={str(p.relative_to(ROOT)): sha(p) for p in evidence},
        max_GPU_seconds=3600, role='old exposed development; not formal/full LIBERO-Plus',
        training_plan_sha256=training['identity_sha256'], valid_policy_failures_never_rerun=True,
        training_accounting=raw, training_GPU_seconds=int(row[2]),
        past_smoke_GPU_seconds=admission['actual_smoke_GPU_seconds'], prior_v10_GPU_seconds=4885,
        maximum_cohort_GPU_seconds=maximum,
        CPU_checkpoint_check='all trainable values finite; step2000, H17, independent C0; no CUDA',
        primary_controls='reuse completed v8 augmentation_only2000 and memory_consistency2000')
    plan['identity_sha256'] = digest(plan)
    target.write_text(json.dumps(plan, indent=2) + '\n')
    if args.submit:
        response = subprocess.run(['sbatch', '--parsable', str(evaluation / 'evaluate.sbatch')],
                                 capture_output=True, text=True, check=True, timeout=20).stdout.strip()
        handle = response.split(';')[0]; assert handle.isdigit()
        path = BASE / 'evidence/evaluation_job.json'
        record = dict(job_id=handle, state='submitted_not_completed', plan_sha256=plan['identity_sha256'])
        path.write_text(json.dumps(record, indent=2) + '\n')
        reply = subprocess.run(['sbatch', '--parsable', '--dependency=afterany:' + handle,
            str(BASE / 'orchestration/report_evaluation.sbatch')], capture_output=True, text=True,
            check=True, timeout=20).stdout.strip()
        summary = reply.split(';')[0]; assert summary.isdigit()
        record['CPU_summary_job'] = summary; path.write_text(json.dumps(record, indent=2) + '\n')
        print(json.dumps(dict(submitted=handle, max_new_trials=40, CPU_summary_job=summary)))
    else: print('Locked40-case evaluation; not submitted')


if __name__ == '__main__': main()
