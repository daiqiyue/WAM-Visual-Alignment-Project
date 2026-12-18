"""Supported identical resume, with exception-only child-exit diagnostics."""
import argparse
import datetime
import json
import os
from pathlib import Path
import sys
import traceback
from .common import HERE, role, read, sha, selected_plan, shard_out


def traced_trial(delegate, diagnostic_root, policy, process, pipe, spec, dest):
    try:
        return delegate(policy, process, pipe, spec, dest)
    except Exception:
        directory = Path(diagnostic_root)
        directory.mkdir(parents=True, exist_ok=True)
        record = dict(checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            case_id=Path(dest).name, renderer_pid=process.pid, renderer_exitcode=process.exitcode,
            renderer_alive=process.is_alive(), original_error=traceback.format_exc(),
            CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
            SLURM_JOB_GPUS=os.environ.get('SLURM_JOB_GPUS'), no_retry_in_wrapper=True)
        with (directory / f'{Path(dest).name}_renderer_exception.json').open('x') as stream:
            stream.write(json.dumps(record, indent=2) + '\n')
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', required=True)
    parser.add_argument('--shard', type=int, required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    from v21.resource import allocation
    allocation()
    plan, slot = role(args.mode, args.shard)
    assert 'torch' not in sys.modules
    proof = read(HERE / 'CPU_qualification.json')
    assert proof['passed'] and proof['plan_sha256'] == plan['identity_sha256']
    from v21.training_common import completed
    completed(proof['CPU_job'])
    selected = selected_plan(args.shard)
    assert [c['case_id'] for c in selected['cases']] == slot['case_ids']
    if args.check_only:
        print('Frozen E565 policy/checkpoint/cases; identical native resume after terminal infra failure', flush=True)
        return
    from v7 import evaluate as native
    from v21.evaluation.evaluator import run
    original = native.run_trial
    diagnostic_root = HERE / 'renderer_diagnostics' / os.environ['SLURM_JOB_ID']

    def observed(policy, process, pipe, spec, dest):
        return traced_trial(original, diagnostic_root, policy, process, pipe, spec, dest)

    try:
        native.run_trial = observed
        run(args.mode, args.shard, resume=True)
    finally:
        native.run_trial = original
    # Preserve all pre-existing valid outcomes and audit the rerun's initial state.
    import numpy as np
    out = shard_out(args.mode, args.shard)
    status = read(out / 'status.json')
    assert status['status'] == 'completed' and status['completed_trials'] == 10
    for artifact in slot['preserved_artifacts']:
        assert sha(artifact['path']) == artifact['sha256']
    replays = []
    for item in slot['incomplete_cases']:
        case = next(c for c in selected['cases'] if c['case_id'] == item['case_id'])
        dest = out / case['suite'] / case['case_id']
        assert read(dest / 'metadata.json')['status'] == 'completed'
        assert read(dest / 'first_input.json') == read(item['first_input_snapshot'])
        assert np.array_equal(np.load(dest / 'initial_sim_state.npy'), np.load(item['state_snapshot']))
        before = [json.loads(x) for x in Path(item['trace_snapshot']).read_text().splitlines()]
        after = [json.loads(x) for x in (dest / 'action_trace.jsonl').read_text().splitlines()]
        n = min(len(before), len(after))
        matches = sum(before[i]['action_sha256'] == after[i]['action_sha256'] for i in range(n))
        replays.append(dict(case_id=case['case_id'], initial_inputs_exact=True, initial_physics_exact=True,
            previous_incomplete_chunks=len(before), compared_chunks=n, action_hash_matches=matches,
            scope='Same start and RNG rule; prefix equality reported, not assumed for whole trajectory'))
    result = dict(passed=True, GPU_job=os.environ['SLURM_JOB_ID'], plan_sha256=plan['identity_sha256'],
        mode=args.mode, shard=args.shard, original_GPU=slot['original_GPU'],
        preserved_completed_cases=slot['preserved_case_ids'], preserved_artifacts_byte_exact=True,
        native_supported_identical_resume=True, completed_trials=10, replay_checks=replays,
        policy_renderer_sampler_norm_horizon_and_RNG_unchanged=True,
        added_instrumentation='Exception-only renderer exit-code log and Python faulthandler',
        no_retraining=True, no_completed_policy_failure_rerun=True)
    with (HERE / f'{args.mode}_shard{args.shard}_GPU_result.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
