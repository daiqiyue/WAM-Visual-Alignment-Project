"""Fail closed unless locked H17 training and recovery actually completed."""
import argparse
import json
from pathlib import Path
import subprocess
from v10.launch import gate, sha, digest

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    pipeline_path = BASE / 'evidence/evaluation_pipeline_preflight.json'
    pipeline = json.loads(pipeline_path.read_text())
    assert pipeline['status'] == 'passed_actual_control80_and_real_log_plotting'
    for relative, expected in pipeline['source_sha256'].items():
        assert sha(ROOT / relative) == expected, relative
    for relative, expected in pipeline['evidence_sha256'].items():
        assert sha(ROOT / relative) == expected, relative
    training = gate('full')
    full_job = json.loads((BASE / 'evidence/full_job.json').read_text())['job_id']
    raw = subprocess.run(['sacct', '-j', full_job, '-X', '-nP', '--format=JobIDRaw,State,ElapsedRaw,ExitCode'],
                         capture_output=True, text=True, check=True, timeout=20).stdout
    row = next(line.split('|') for line in raw.splitlines() if line.startswith(full_job + '|'))
    assert row[1] == 'COMPLETED' and row[3] == '0:0', row
    out = BASE / 'outputs' / training['labels']['full'] / 'warm_theia/seed0'
    state = json.loads((out / 'status.json').read_text())
    assert state['job_id'] == full_job and state['status'] == 'completed' and state['updates_completed'] == 2000
    assert state['resume_test']['passed'] and state['resume_test']['parameter_max_abs_difference'] == 0
    assert state['inference_test']['exact_repeat']
    for name in ['initial_parity.json', 'restore_loss_checks.json']:
        assert json.loads((out / name).read_text())['passed']
    for name, expected in training['sources'].items():
        assert sha(out / 'source_snapshot_complete' / name) == expected
    # CPU finite/metadata check of the exact retained endpoint, no model inference.
    import torch
    assert not torch.cuda.is_initialized()
    checkpoint = out / 'step_02000_locked.pt'
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert payload['step'] == 2000 and payload['initialization']['teacher_alignment_layer'] == 17
    assert payload['initialization'] == json.loads((out / 'initialization.json').read_text())
    assert all(torch.isfinite(p).all() for p in payload['parameters'].values())
    assert not torch.cuda.is_initialized()
    evaluation = BASE / 'evaluation'
    target = evaluation / 'evidence/control2000_plan.json'
    assert not target.exists(), 'Preserve the existing locked evaluation and its job handle'
    sources = dict(training['sources'])
    for p in list(evaluation.glob('*.py')) + [evaluation / 'evaluate.sbatch',
              BASE / 'orchestration/prepare_evaluation.py', BASE / 'orchestration/report_evaluation.sbatch']:
        sources[str(p.relative_to(ROOT))] = sha(p)
    evidence_paths = [out / p for p in ['status.json', 'initial_parity.json', 'restore_loss_checks.json', 'protocol.json']]
    evidence_paths += [BASE / 'evidence/pilot_admission.json', BASE / 'evidence/smoke_plan.json', pipeline_path]
    cases = training['evaluation_cases']
    assert len(cases) == 40 and sum(c['suite'] == 'clean' for c in cases) == 10
    plan = dict(models=[dict(mode='warm_theia', training_seed=0, step=2000,
                             checkpoint=str(checkpoint), shared_checkpoint=str(checkpoint.resolve()), sha256=sha(checkpoint))],
                cases=cases, trials_per_model=40, max_new_rollouts=40,
                sources=sources, evidence_sha256={str(p.relative_to(ROOT)): sha(p) for p in evidence_paths},
                max_GPU_seconds=3600, role='old exposed development; not formal/full LIBERO-Plus',
                training_plan_sha256=training['identity_sha256'], valid_policy_failures_never_rerun=True,
                training_accounting=raw, past_smoke_GPU_seconds=json.loads((BASE / 'evidence/pilot_admission.json').read_text())['actual_smoke_GPU_seconds'],
                training_GPU_seconds=int(row[2]), CPU_checkpoint_check='all trainable values finite, step2000, H17 initialization; no CUDA')
    plan['identity_sha256'] = digest(plan)
    target.parent.mkdir(parents=True, exist_ok=True); target.write_text(json.dumps(plan, indent=2) + '\n')
    if args.submit:
        response = subprocess.run(['sbatch', '--parsable', str(evaluation / 'evaluate.sbatch')],
                                  capture_output=True, text=True, check=True, timeout=20).stdout.strip()
        job = response.split(';')[0]; assert job.isdigit()
        handle = BASE / 'evidence/evaluation_job.json'
        record = dict(job_id=job, state='submitted_not_completed', plan_sha256=plan['identity_sha256'])
        handle.write_text(json.dumps(record, indent=2) + '\n')
        response = subprocess.run(['sbatch', '--parsable', '--dependency=afterany:' + job,
                                   str(BASE / 'orchestration/report_evaluation.sbatch')],
                                  capture_output=True, text=True, check=True, timeout=20).stdout.strip()
        summary_job = response.split(';')[0]; assert summary_job.isdigit()
        record['CPU_summary_job'] = summary_job
        handle.write_text(json.dumps(record, indent=2) + '\n')
        print(json.dumps(dict(submitted=job, max_new_trials=40, CPU_summary_job=summary_job)))
    else:
        print('Locked40-case evaluation; not submitted')


if __name__ == '__main__':
    main()
