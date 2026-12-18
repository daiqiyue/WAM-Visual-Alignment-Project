"""CPU archive/qualification before any resumed outcome; original sources unchanged."""
import ast
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
from .common import HERE, ROOT, SLOTS, read, sha, digest, source_gate, selected_plan, shard_out


def account(job):
    raw = subprocess.check_output(['sacct', '-n', '-P', '-j', job,
        '--format=JobID,State,ElapsedRaw,ExitCode,NodeList'], text=True)
    row = next(s.split('|') for s in raw.splitlines() if s.split('|')[0] == job)
    return dict(job=job, state=row[1], allocated_GPU_seconds=int(row[2]), exit_code=row[3], node=row[4])


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    training, evaluation = source_gate()
    assert not (HERE / 'plan.json').exists() and not (HERE.parent / 'summary.json').exists()
    from v13.orchestration.audit import audit_case
    slots = []
    for mode, shard, job in SLOTS:
        selected = selected_plan(shard)
        model = next(m for m in selected['models'] if m['mode'] == mode)
        out = shard_out(mode, shard)
        status = read(out / 'status.json')
        resource = account(job)
        assert resource['state'] == 'FAILED' and resource['exit_code'] == '1:0'
        assert status['status'] == 'infrastructure_error' and status['job_id'] == job
        assert 'EOFError' in status['error'] and 'BrokenPipeError' in status['error']
        archive = HERE / 'archive' / f'{mode}_shard{shard}'
        archive.mkdir(parents=True, exist_ok=False)
        for src in [out / 'status.json', out / 'checkpoint_restore_exact.json',
                    HERE.parent / 'jobs' / f'control-{job}.log']:
            shutil.copy2(src, archive / src.name)
        preserved, preserved_ids, incomplete = [], [], []
        valid = []
        for case in selected['cases']:
            dest = out / case['suite'] / case['case_id']
            metadata = dest / 'metadata.json'
            if metadata.exists() and read(metadata).get('status') == 'completed':
                row, _ = audit_case(selected, model, out, case)
                valid.append(dict(case_id=case['case_id'], success=row['success'], steps=row['steps'], termination_reason=row['termination_reason']))
                preserved_ids.append(case['case_id'])
                for name in ['metadata.json', 'reset.json', 'first_input.json', 'initial_sim_state.npy',
                             'actions.npy', 'action_trace.jsonl', 'simulator_rollout.mp4']:
                    path = dest / name
                    preserved.append(dict(path=str(path), sha256=sha(path)))
            elif dest.exists() and (dest / 'action_trace.jsonl').exists():
                assert not metadata.exists(), 'Do not reclassify any completed policy outcome'
                target = archive / case['case_id']
                target.mkdir()
                for name in ['action_trace.jsonl', 'first_input.json', 'initial_sim_state.npy', 'reset.json']:
                    shutil.copy2(dest / name, target / name)
                incomplete.append(dict(case_id=case['case_id'],
                    trace_snapshot=str(target / 'action_trace.jsonl'),
                    first_input_snapshot=str(target / 'first_input.json'), state_snapshot=str(target / 'initial_sim_state.npy')))
        assert len(valid) == status['completed_trials'] == 1 and len(incomplete) == 1
        slots.append(dict(mode=mode, shard=shard, original_GPU=job, original_failure=resource,
            original_status_snapshot=str(archive / 'status.json'),
            original_root_error='Renderer died/pipe EOF; cleanup BrokenPipe masked EOF. No child traceback or exit signal stored; root cause unproven.',
            case_ids=[c['case_id'] for c in selected['cases']], preserved_case_ids=preserved_ids,
            preserved_outcomes=valid, preserved_artifacts=preserved, incomplete_cases=incomplete,
            planned_new_valid_trials=10 - len(valid)))
    sources = {}
    paths = list(HERE.glob('*.py')) + list(HERE.glob('*.sbatch')) + list((HERE / 'archive').rglob('*'))
    paths += [HERE.parent / 'source_plan.json', HERE.parent / 'binding.json', HERE.parent / 'jobs.json',
              HERE.parent / 'post_analysis_revision1/plan.json', HERE.parent / 'post_analysis_revision1/CPU_qualification.json']
    for path in paths:
        if not path.is_file():
            continue
        if path.suffix == '.py':
            ast.parse(path.read_text(), filename=str(path))
        if path.suffix == '.sbatch':
            subprocess.run(['bash', '-n', str(path)], check=True)
        sources[str(path.relative_to(ROOT))] = sha(path)
    plan = dict(state='frozen_identical_resume_after_two_terminal_renderer_failures',
        created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        training_plan_sha256=training['identity_sha256'], original_policy_source_sha256=evaluation['identity_sha256'],
        selection='Only original terminal infrastructure-error slots; keep every completed outcome regardless of success',
        slots=slots, preserved_valid_outcomes=2, incomplete_attempts=2, planned_new_valid_trials=18,
        original_valid_total=62, final_valid_total_required=80, maximum_recovery_attempts_per_slot=1,
        policy_checkpoint_cases_sampler_horizon_teacher_head_LR_and_RNG_change=False,
        resource_only_changes='Alternative healthy H100 nodes; same oneGPU8CPU96G45min. Enable faulthandler and exception-only child-exit log.',
        failure_cause='Unknown renderer termination; no evidence yet that a GPU mapping/model/action error caused it. Do not claim a proven hardware fix.',
        accounting='Include original739/1254 failed GPU seconds once plus both resumed segments. Latency scopes separate; no pooled median from medians.',
        formal_or_reserved=False, goal_achieved=False, sources=sources)
    plan['identity_sha256'] = digest(plan)
    with (HERE / 'plan.json').open('x') as stream:
        stream.write(json.dumps(plan, indent=2) + '\n')
    # The diagnostic wrapper delegates once, preserves returns, and rethrows failures.
    from .launch import traced_trial
    sentinel = object()
    calls = []
    def normal(*args):
        calls.append(args)
        return sentinel
    assert traced_trial(normal, HERE / 'normal_probe_unused', None, None, None, None, Path('case')) is sentinel
    assert len(calls) == 1 and not (HERE / 'normal_probe_unused').exists()
    from .common import gate
    assert gate()['identity_sha256'] == plan['identity_sha256']
    proof = dict(passed=True, CPU_job=os.environ['SLURM_JOB_ID'], plan_sha256=plan['identity_sha256'],
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        terminal_original_infra_failures_verified=2, completed_cases_audited_and_preserved=2,
        no_completed_policy_failure_selected_for_rerun=True, native_policy_and_run_trial_unchanged=True,
        exception_wrapper_delegates_exactly_once_and_return_identity_preserved=True,
        source_and_batch_syntax_checked=True, new_GPU_jobs=0, new_policy_rollouts=0)
    with (HERE / 'CPU_qualification.json').open('x') as stream:
        stream.write(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof, indent=2))


if __name__ == '__main__':
    main()
