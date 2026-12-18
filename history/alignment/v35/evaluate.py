"""Candidate evaluation reusing v34 paired policy, renderer, and rollout contracts."""
from argparse import ArgumentParser
import json
import multiprocessing
import os
from pathlib import Path
import time
import traceback
import numpy as np
import torch

from v3.evaluate import run_trial
from v6.checkpoint import load
from v33.common import SHARED, digest
from v33.evaluate import render_server
from v34.common import ROOT, allocation, sha, write
from v34.evaluate import Policy
from v34 import safe_storage
from .full_train import runtime_factory

BASE = ROOT / 'alignment/v35'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v35_action_prioritized_alignment'
ARMS = ['projected']


def load_plan(name):
    assert name == 'training_plan.json'
    plan = json.loads((BASE / name).read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected, path
    return plan


def storage_check(anticipated_bytes=0):
    safe_storage.BASE = BASE
    return safe_storage.storage_check(anticipated_bytes)


def build_runtime(out, arm, plan, inference=False):
    assert arm == 'projected'
    return runtime_factory(out, plan, inference=inference)


def main():
    parser = ArgumentParser()
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--shard', type=int, choices=range(7), required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    plan = load_plan('training_plan.json')
    allocation()
    storage_check(1_000_000_000)
    model = json.loads((BASE / 'evaluation_models.json').read_text())['models'][args.arm]
    assert sha(model['checkpoint']) == model['sha256']
    selected = plan['evaluation']['cases'][20 * args.shard:20 * (args.shard + 1)]
    assert len(selected) == 20
    out = BASE / 'evaluation' / args.arm / f'shard{args.shard}'
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / 'status.json'
    assert not status_path.exists() or args.resume
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    runtime = build_runtime(out, args.arm, plan, inference=True)
    payload = load(model['checkpoint'], runtime)
    assert payload['step'] == 20000
    restored = len(payload['parameters'])
    del payload
    if hasattr(runtime.model, 'alignment_projector'):
        del runtime.model.alignment_projector
    assert runtime.teacher is None
    runtime.model.eval().requires_grad_(False)
    policy = Policy(runtime, args.arm)
    from isolated_render import test_ipc_equivalence
    test_ipc_equivalence(policy, out)
    policy.latencies.clear()
    status = dict(status='running', arm=args.arm, shard=args.shard, job_id=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'], checkpoint_sha256=model['sha256'],
        strict_restored_trainable_tensors=restored, completed_trials=0, results=[])
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    try:
        context = multiprocessing.get_context('spawn')
        for suite in sorted({case['suite'] for case in selected}):
            folder = ASSETS / 'rollouts' / args.arm / suite
            folder.mkdir(parents=True, exist_ok=True)
            parent, child = context.Pipe()
            process = context.Process(target=render_server, args=(child, suite, str(folder), runtime.mode))
            process.start()
            child.close()
            try:
                for case in [c for c in selected if c['suite'] == suite]:
                    storage_check(100_000_000)
                    destination = folder / case['case_id']
                    destination.mkdir(exist_ok=True)
                    metadata = destination / 'metadata.json'
                    if metadata.exists() and json.loads(metadata.read_text()).get('v35_completed'):
                        assert args.resume
                        result = json.loads(metadata.read_text())
                        assert result['checkpoint_sha256'] == model['sha256']
                        assert result['protocol_sha256'] == plan['identity_sha256']
                    else:
                        if any(destination.iterdir()):
                            assert args.resume
                            destination.rename(destination.with_name(destination.name + '_infrastructure_' + str(time.time_ns())))
                            destination.mkdir()
                        policy.dest, policy.case_id = destination, case['case_id']
                        result = run_trial(policy, process, parent, case['spec'], destination)
                        result.update(v35_completed=True, arm=args.arm, case_id=case['case_id'],
                            task_index=case['task_index'], category=case['category'], suite=suite,
                            checkpoint_sha256=model['sha256'], protocol_sha256=plan['identity_sha256'],
                            source='v35 prelocked exposed development', job_id=os.environ['SLURM_JOB_ID'])
                        write(metadata, result)
                    assert result['status'] == 'completed' and result['reset_and_all_chunk_seeds_verified']
                    trace = [json.loads(line) for line in (destination / 'action_trace.jsonl').read_text().splitlines()]
                    assert len(trace) == (result['steps'] + 7) // 8
                    assert all(row['chunk'] == i and row['counter_before'] == i and row['video_seed'] == 7 + i and row['action_seed'] == 8 + i for i, row in enumerate(trace))
                    reset = json.loads((destination / 'reset.json').read_text())
                    assert reset['counter'] == 0 and reset['reference_cache_entries_after'] == 0
                    assert json.loads((destination / 'canonical_start_guard.json').read_text())['passed']
                    assert json.loads((destination / 'raw_initial_state_guard.json').read_text())['passed']
                    status['results'].append(dict(case_id=case['case_id'], metadata=str(metadata), success=result['success'], steps=result['steps']))
                    status['completed_trials'] += 1
                    write(status_path, status)
                    print(json.dumps(dict(arm=args.arm, completed=status['completed_trials'], case=case['case_id'])), flush=True)
            finally:
                if process.is_alive():
                    parent.send(('stop',))
                    process.join(5)
                if process.is_alive():
                    process.terminate()
                    process.join(5)
                parent.close()
        status.update(status='completed', elapsed_seconds=time.monotonic() - started,
                      peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(), chunk_latency_seconds=policy.latencies)
    except Exception:
        status.update(status='infrastructure_error', error=traceback.format_exc())
        raise
    finally:
        write(status_path, status)


if __name__ == '__main__':
    main()
