"""Prelocked exposed-development evaluation with exact initialization guards."""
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
from v7.evaluate import Policy as OriginalPolicy
from v33.evaluate import array_hash, render_server
from .common import ASSETS, BASE, allocation, load_plan, sha, storage_check, write
from .train import ARMS, build_runtime


class Policy(OriginalPolicy):
    def __init__(self, runtime, arm):
        super().__init__(runtime)
        self.arm = arm
        self.case_id = None

    def action(self, current, seed):
        if self.calls == 0:
            state = np.load(self.dest / 'initial_sim_state.npy', allow_pickle=False)
            actual = dict(image_sha256=array_hash(current.image), wrist_sha256=array_hash(current.wrist_image),
                proprio_sha256=array_hash(current.proprio), instruction=current.instruction,
                post_warmup_simulator_state_sha256=array_hash(state))
            canonical = ASSETS / 'canonical_starts' / (self.case_id + '.json')
            if self.arm == 'baseline' and not canonical.exists():
                write(canonical, actual)
            assert json.loads(canonical.read_text()) == actual, ('Different paired initial state/input', self.case_id)
            write(self.dest / 'canonical_start_guard.json', dict(passed=True, canonical=str(canonical), actual=actual))
        return super().action(current, seed)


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
                    if metadata.exists() and json.loads(metadata.read_text()).get('v34_completed'):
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
                        result.update(v34_completed=True, arm=args.arm, case_id=case['case_id'],
                            task_index=case['task_index'], category=case['category'], suite=suite,
                            checkpoint_sha256=model['sha256'], protocol_sha256=plan['identity_sha256'],
                            source='v34 prelocked exposed development', job_id=os.environ['SLURM_JOB_ID'])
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
