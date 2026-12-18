"""Freeze a faster schedule before any new outcome; preserve original fixed cases."""
import datetime
import json
import subprocess
from .common import ROOT, BASE, HERE, previous_source_gate, read, sha, digest


def main():
    training, previous = previous_source_gate(); target = HERE / 'source_plan.json'; assert not target.exists()
    assert not (BASE / 'evaluation/jobs.json').exists(), 'Original serial execution already submitted: do not duplicate'
    deployment = read(BASE / 'evaluation/deployment_check_summary.json')
    assert deployment['status'] == 'completed_real_native_loss_head_removal_check'
    probe = read(HERE / 'render_probe_summary.json')
    assert probe['status'] == 'completed_all40_reordered_initial_observations_and_physics_exact'
    assert len(probe['cases']) == 40 and probe['policy_actions'] == probe['neural_policy_calls'] == 0
    probe_plan = read(HERE / 'render_probe_plan.json')
    assert digest({k: v for k, v in probe_plan.items() if k != 'identity_sha256'}) == probe['plan_sha256']
    for name, expected in probe_plan['sources'].items(): assert sha(ROOT / name) == expected, name
    raw = subprocess.check_output(['sacct', '-j', probe['GPU_job'], '-n', '-P', '--format=JobID,State,ElapsedRaw,ExitCode'], text=True)
    record = next(s.split('|') for s in raw.splitlines() if s.split('|')[0] == probe['GPU_job'])
    assert record[1] == 'COMPLETED' and record[3] == '0:0'
    mapping = read(BASE / 'post_analysis_revision1/CPU_preflight.json'); assert mapping['passed']
    ids = [c['case_id'] for c in training['evaluation_cases']]
    shards = [dict(shard=s, case_ids=[c for i, c in enumerate(ids) if i % 4 == s]) for s in range(4)]
    assert len(set(c for part in shards for c in part['case_ids'])) == 40
    sources = dict(previous['sources'])
    sources.update(probe_plan['sources'])
    for path in [*sorted(HERE.glob('*.py')), *sorted(HERE.glob('*.sbatch')),
                 BASE / 'evaluation/source_plan.json', BASE / 'post_analysis_revision1/CPU_preflight.json',
                 BASE / 'post_analysis_revision1/case_mapping.json', BASE / 'post_analysis_revision1/case_mapping.csv',
                 HERE / 'render_probe_plan.json', HERE / 'render_probe_summary.json']:
        sources[str(path.relative_to(ROOT))] = sha(path)
    value = dict(status='frozen_same80_more_parallel_execution_before_any_new_outcome',
                 created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 training_plan_sha256=training['identity_sha256'], previous_evaluation_source_sha256=previous['identity_sha256'],
                 cases_sha256=training['evaluation_cases_sha256'], sources=sources, shards=shards,
                 partition_rule='Original fixed evaluation_cases ordinal modulo4; ten cases each; independent of outcomes',
                 new_rollouts=80, reused_reference_rollouts=80, training_seed=0, fixed_updates=5000,
                 expected_GPU_evaluation_jobs=8, GPUs_per_job=1, scheduling='Slurm account/QOS actual permissions; jobs may queue',
                 performance_tradeoff='More repeated C0 staging/runtime starts increase GPU-hours; fewer serial trials shorten wallclock. No total GPU-hour soft cap.',
                 native_body_edits='Only shard output path after same parent layout/seed adapter; native Policy, reset, run_trial, rendering, action sampler unchanged',
                 task_bootstrap=previous['task_bootstrap'], latency='Native per-job medians only; no mean of medians reported as pooled median',
                 source_reuse='Same admitted340 final checkpoints, restore then drop4 loss-only tensors; same real16 deployment proof',
                 render_probe_GPU_job=probe['GPU_job'], render_probe_GPU_allocated_seconds=int(record[2]),
                 real_reordered_initial_RGB_proprio_instruction_and_physics_exact_cases=40,
                 cases_unchanged=True, RNG_rule_unchanged=True, no_case_additions=True, formal_or_reserved=False,
                 no_auto_training_tuning_or_reserved=True, goal_achieved=False)
    value['identity_sha256'] = digest(value); target.write_text(json.dumps(value, indent=2) + '\n')
    (HERE / 'jobs').mkdir(exist_ok=True)
    print(json.dumps({k: v for k, v in value.items() if k != 'sources'}, indent=2))


if __name__ == '__main__':
    main()
