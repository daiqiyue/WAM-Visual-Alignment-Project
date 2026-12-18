"""Fixed reserved-case evaluation with original action execution and reset rules."""
from argparse import ArgumentParser
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import torch

from v3.evaluate import Proxy, run_trial
from v7.evaluate import Policy as OriginalPolicy
from v6.checkpoint import load
from .common import ASSETS, BASE, ROOT, allocation, load_plan, sha, storage_check, write


def array_hash(value):
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def render_server(pipe, suite, root, name):
    """Record and verify the requested raw state while preserving native stepping."""
    try:
        from simulator_logging import prepare_simulator_logging
        prepare_simulator_logging(Path(root))
        if suite == 'clean':
            package = ROOT / 'phase1/vendor/LIBERO'
            os.environ['LIBERO_CONFIG_PATH'] = str(ROOT / 'phase1/configs/libero')
        else:
            package = ROOT / 'alignment/vendor/LIBERO-plus'
            os.environ['LIBERO_CONFIG_PATH'] = str(ROOT / 'alignment/configs/libero_plus')
        sys.path.insert(0, str(package))
        from bind_egl_cuda import bind_egl_to_current_cuda
        bind_egl_to_current_cuda(Path(root) / 'binding')
        import libero.libero.envs as environments
        original = environments.OffScreenRenderEnv
        context = {}

        class CheckedEnvironment(original):
            def set_init_state(self, state):
                values = np.asarray(state, dtype=np.float64)
                assert np.array_equal(values, context['expected']), 'Requested raw physical state differs'
                write(context['destination'] / 'raw_initial_state_guard.json', dict(
                    passed=True, canonical_float64_sha256=array_hash(values),
                    requested_init_state_id=context['index'], source=context['source']))
                result = super().set_init_state(state)
                self.recorded_warmup_steps = 0
                return result

            def step(self, action):
                result = super().step(action)
                if hasattr(self, 'recorded_warmup_steps'):
                    self.recorded_warmup_steps += 1
                    if self.recorded_warmup_steps == 10:
                        np.save(context['destination'] / 'initial_sim_state.npy', self.sim.get_state().flatten())
                return result

        environments.OffScreenRenderEnv = CheckedEnvironment
        torch.set_num_threads(8)
        while True:
            message = pipe.recv()
            if message[0] == 'stop':
                return
            _, spec, destination = message
            destination = Path(destination)
            source = package / 'libero/libero/init_files/libero_10' / (spec['base_task_name'] + '.pruned_init')
            states = torch.load(source, map_location='cpu', weights_only=False)
            context.update(expected=np.asarray(states[spec['init_state_id']], dtype=np.float64),
                           index=spec['init_state_id'], source=str(source), destination=destination)
            proxy = Proxy(pipe, name)
            if suite == 'clean':
                from libero.libero import benchmark
                from run_diagnostic import rollout
                benchmark_suite = benchmark.get_benchmark_dict()['libero_10']()
                task = next(benchmark_suite.get_task(i) for i in range(benchmark_suite.n_tasks)
                            if benchmark_suite.get_task(i).name == spec['base_task_name'])
                result = rollout(proxy, task.language, destination, initialization_seed=7,
                                 init_state_id=spec['init_state_id'], record_video=True)
            else:
                from evaluate_plus import run
                result = run(proxy, spec, destination, record_video=True)
            pipe.send(('result', result))
    except Exception:
        pipe.send(('error', traceback.format_exc()))
    finally:
        pipe.close()


class Policy(OriginalPolicy):
    def __init__(self, runtime, arm):
        super().__init__(runtime)
        self.arm = arm
        self.case_id = None

    def action(self, current, seed):
        if self.calls == 0 and self.dest is not None:
            state = np.load(self.dest / 'initial_sim_state.npy', allow_pickle=False)
            actual = dict(image_sha256=array_hash(current.image), wrist_sha256=array_hash(current.wrist_image),
                          proprio_sha256=array_hash(current.proprio), instruction=current.instruction,
                          post_warmup_simulator_state_sha256=array_hash(state))
            destination = ASSETS / 'canonical_starts' / (self.case_id + '.json')
            if self.arm == 'baseline':
                if destination.exists():
                    assert json.loads(destination.read_text()) == actual
                else:
                    write(destination, actual)
            else:
                assert json.loads(destination.read_text()) == actual, ('Different paired initial state/input', self.case_id)
            write(self.dest / 'canonical_start_guard.json', dict(passed=True, canonical=str(destination), actual=actual))
        return super().action(current, seed)


def main():
    parser = ArgumentParser()
    parser.add_argument('--arm', choices=['baseline', 'patch', 'relation', 'cross_view', 'temporal_stage'], required=True)
    parser.add_argument('--shard', type=int, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    plan = load_plan()
    allocation()
    storage_check(2_000_000_000)
    lock = json.loads((BASE / 'evaluation_models.json').read_text())
    model = lock['models'][args.arm]
    assert sha(model['checkpoint']) == model['sha256']
    selected = plan['evaluation']['cases'][20 * args.shard:20 * (args.shard + 1)]
    assert len(selected) == 20
    out = BASE / 'evaluation' / args.arm / f'shard{args.shard}'
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / 'status.json'
    if status_path.exists():
        assert args.resume
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    if args.arm == 'baseline':
        from v7.runtime import WarmRuntime
        runtime = WarmRuntime(out, 'warm_baseline', 0, inference=True)
    elif args.arm == 'patch':
        from v10.runtime import WarmRuntime
        runtime = WarmRuntime(out, 'warm_theia', 0, inference=True, alignment_layer=17)
    else:
        from . import train
        train.METHOD = args.arm
        train.PLAN = plan
        runtime = train.Runtime(out, 'warm_theia', 0, inference=True)
    payload = load(model['checkpoint'], runtime)
    assert payload['step'] == 2000
    restored = len(payload['parameters'])
    del payload
    if hasattr(runtime.model, 'alignment_projector'):
        del runtime.model.alignment_projector
    runtime.model.eval().requires_grad_(False)
    assert runtime.teacher is None
    policy = Policy(runtime, args.arm)
    from isolated_render import test_ipc_equivalence
    test_ipc_equivalence(policy, out)
    policy.latencies.clear()
    status = dict(status='running', arm=args.arm, shard=args.shard, job_id=os.environ['SLURM_JOB_ID'],
                  plan_sha256=plan['identity_sha256'], checkpoint_sha256=model['sha256'],
                  strict_restored_trainable_tensors=restored, completed_trials=0, results=[])
    write(status_path, status)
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
                    if metadata.exists() and json.loads(metadata.read_text()).get('v33_completed'):
                        assert args.resume
                        result = json.loads(metadata.read_text())
                        assert result['checkpoint_sha256'] == model['sha256']
                    else:
                        if any(destination.iterdir()):
                            assert args.resume
                            destination.rename(destination.with_name(destination.name + '_infrastructure_' + str(time.time_ns())))
                            destination.mkdir()
                        policy.dest = destination
                        policy.case_id = case['case_id']
                        result = run_trial(policy, process, parent, case['spec'], destination)
                        result.update(v33_completed=True, arm=args.arm, case_id=case['case_id'],
                                      task_index=case['task_index'], category=case['category'], suite=suite,
                                      checkpoint_sha256=model['sha256'], protocol_sha256=plan['identity_sha256'],
                                      source='v33 prelocked reserved LIBERO10/Plus visual subset',
                                      job_id=os.environ['SLURM_JOB_ID'])
                        write(metadata, result)
                    assert result['status'] == 'completed' and result['reset_and_all_chunk_seeds_verified']
                    trace = [json.loads(line) for line in (destination / 'action_trace.jsonl').read_text().splitlines()]
                    assert len(trace) == (result['steps'] + 7) // 8
                    assert all(row['chunk'] == i and row['counter_before'] == i and row['video_seed'] == 7 + i and row['action_seed'] == 8 + i for i, row in enumerate(trace))
                    reset = json.loads((destination / 'reset.json').read_text())
                    assert reset['counter'] == 0 and reset['reference_cache_entries_after'] == 0
                    assert json.loads((destination / 'canonical_start_guard.json').read_text())['passed']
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
                      peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
                      chunk_latency_seconds=policy.latencies)
    except Exception:
        status.update(status='infrastructure_error', error=traceback.format_exc())
        raise
    finally:
        write(status_path, status)


if __name__ == '__main__':
    main()
