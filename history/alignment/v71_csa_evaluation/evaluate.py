"""Already-trainedCSA20k prelocked development evaluation; native rollout protocol unchanged."""
from argparse import ArgumentParser
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import torch

from v3.evaluate import run_trial
from v33.common import ROOT, SHARED, allocation, digest, now, sha, write
from v33.evaluate import render_server
from v34 import safe_storage
from v34.evaluate_repair import Policy, install
from v34.evaluation_claim import claim
from .inference import ARMS, restore

BASE = ROOT / 'alignment/v71_csa_evaluation'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v71_csa_evaluation'


def folder_key(arm):
    return arm


def load_plan():
    plan = json.loads((BASE / 'evaluation_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for relative, expected in plan['sources'].items():
        assert sha(ROOT / relative) == expected, relative
    return plan


def validate_result(destination, result, case, model, plan):
    assert result['status'] == 'completed'
    assert isinstance(result['success'], bool)
    assert result['reset_and_all_chunk_seeds_verified']
    expected = dict(arm=model['arm'], case_id=case['case_id'], spec=case['spec'],
        checkpoint_sha256=model['sha256'], protocol_sha256=plan['identity_sha256'])
    contract = json.loads((destination / 'trial_contract.json').read_text())
    assert {key: contract[key] for key in expected} == expected
    trace = [json.loads(line) for line in (destination / 'action_trace.jsonl').read_text().splitlines()]
    assert len(trace) == (result['steps'] + 7) // 8
    assert all(row['chunk'] == i and row['counter_before'] == i and row['video_seed'] == 7 + i
               and row['action_seed'] == 8 + i and row['all_finite'] and row['shape'] == [8, 7]
               for i, row in enumerate(trace))
    reset = json.loads((destination / 'reset.json').read_text())
    assert reset['counter'] == 0 and reset['reference_cache_entries_after'] == 0 and reset['RNG_seed'] == 7
    for name in ['canonical_start_guard.json', 'raw_initial_state_guard.json']:
        assert json.loads((destination / name).read_text())['passed']
    return contract


def main():
    parser = ArgumentParser()
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--shard', type=int, choices=range(7), required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    plan = load_plan()
    deployment = json.loads((BASE / 'deployment_verified.json').read_text())
    assert deployment['status'] == 'completed' and deployment['checkpoint_sha256'] == plan['models']['csa_attention']['sha256']
    allocation()
    safe_storage.BASE = BASE
    safe_storage.storage_check(1_000_000_000)
    selected = plan['cases'][20 * args.shard:20 * (args.shard + 1)]
    assert len(selected) == 20
    model = dict(arm=args.arm, **plan['models'][args.arm])
    assert sha(model['checkpoint']) == model['sha256']
    folder = folder_key(args.arm)
    with claim(BASE, folder, args.shard):
        out = BASE / 'evaluation' / folder / f'shard{args.shard}'
        out.mkdir(parents=True, exist_ok=True)
        path = out / 'status.json'
        if path.exists():
            assert args.resume
            old = json.loads(path.read_text())
            assert old['status'] != 'completed'
            assert old['plan_sha256'] == plan['identity_sha256'] and old['checkpoint_sha256'] == model['sha256']
            write(out / 'status_history' / f'{time.time_ns()}.json', old)
        status = dict(status='running', utc=now(), arm=args.arm, shard=args.shard,
            job_id=os.environ['SLURM_JOB_ID'], plan_sha256=plan['identity_sha256'],
            checkpoint_sha256=model['sha256'], planned_trials=20, completed_trials=0, results=[],
            role='new one-seed exposed development, not v3 final or full LIBERO-Plus')
        write(path, status)
        started = time.monotonic()
        try:
            torch.set_num_threads(8)
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
            for relative in plan['sources']:
                target = out / 'source_snapshot' / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    assert sha(target) == plan['sources'][relative]
                else:
                    source = ROOT / relative
                    if source.resolve().is_relative_to(SHARED.resolve()):
                        target.symlink_to(source.resolve())
                    else:
                        shutil.copyfile(source, target)
            runtime, contract = restore(out, args.arm, model['checkpoint'], model['step'])
            policy = Policy(runtime, args.arm)
            install()
            from isolated_render import test_ipc_equivalence
            test_ipc_equivalence(policy, out)
            policy.latencies.clear()
            status['inference_contract'] = contract
            torch.cuda.reset_peak_memory_stats()
            context = multiprocessing.get_context('spawn')
            for suite in sorted({case['suite'] for case in selected}):
                directory = ASSETS / 'rollouts' / folder / suite
                directory.mkdir(parents=True, exist_ok=True)
                parent, child = context.Pipe()
                process = context.Process(target=render_server, args=(child, suite, str(directory), runtime.mode))
                process.start()
                child.close()
                try:
                    for case in [c for c in selected if c['suite'] == suite]:
                        safe_storage.storage_check(100_000_000)
                        destination = directory / case['case_id']
                        destination.mkdir(exist_ok=True)
                        metadata = destination / 'metadata.json'
                        result = json.loads(metadata.read_text()) if metadata.exists() else None
                        if result is not None and result.get('status') == 'completed':
                            # Native run_trial writes its outcome before adapter metadata.
                            # Recover that valid outcome; never rerun a genuine failure.
                            assert args.resume
                            trial_contract = validate_result(destination, result, case, model, plan)
                        else:
                            if any(destination.iterdir()):
                                assert args.resume
                                destination.rename(destination.with_name(destination.name + '_infrastructure_' + str(time.time_ns())))
                                destination.mkdir()
                            trial_contract = dict(arm=args.arm, case_id=case['case_id'], spec=case['spec'],
                                checkpoint_sha256=model['sha256'], protocol_sha256=plan['identity_sha256'],
                                started_job_id=os.environ['SLURM_JOB_ID'], started_utc=now())
                            write(destination / 'trial_contract.json', trial_contract)
                            policy.dest, policy.case_id = destination, case['case_id']
                            latency_start = len(policy.latencies)
                            result = run_trial(policy, process, parent, case['spec'], destination)
                            validate_result(destination, result, case, model, plan)
                            write(destination / 'policy_timing.json', dict(
                                seconds=policy.latencies[latency_start:],
                                scope='complete resident policy, current encoder included when used; excludes renderer/IPC',
                                online_teacher_included=False))
                        result.update(v71_completed=True, arm=args.arm, case_id=case['case_id'],
                            task_index=case['task_index'], category=case['category'], suite=suite,
                            checkpoint_sha256=model['sha256'], protocol_sha256=plan['identity_sha256'],
                            source='v71 alreadytrainedCSA20k exposed development',
                            job_id=trial_contract['started_job_id'])
                        write(metadata, result)
                        status['results'].append(dict(case_id=case['case_id'], metadata=str(metadata),
                            success=result['success'], steps=result['steps']))
                        status['completed_trials'] += 1
                        write(path, status)
                        print(json.dumps(dict(arm=args.arm, completed=status['completed_trials'],
                            case=case['case_id'], success=result['success'], steps=result['steps'])), flush=True)
                finally:
                    if process.is_alive():
                        parent.send(('stop',))
                        process.join(5)
                    if process.is_alive():
                        process.terminate()
                        process.join(5)
                    parent.close()
            assert status['completed_trials'] == 20
            load_plan()
            status.update(status='completed', peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
                chunk_latency_seconds=policy.latencies,
                online_teacher_included=False,
                latency_scope='resident complete policy; excludes renderer and IPC; includes current encoder when used')
        except Exception:
            status.update(status='infrastructure_error', error=traceback.format_exc(),
                          no_policy_failure_imputed=True)
            raise
        finally:
            status.update(finished_utc=now(), elapsed_seconds=time.monotonic() - started)
            write(path, status)


if __name__ == '__main__':
    main()
