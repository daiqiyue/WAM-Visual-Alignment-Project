"""Evaluate the 4-step arm without changing its source native policy."""
from argparse import ArgumentParser
import json
import multiprocessing
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from expanded_plus.environment import hash_array
from v3.evaluate import Policy as NativePolicy
from v33.common import allocation, now, write
from v34.evaluation_claim import claim
from v94_parallel_predictive_evaluation.reset_probe import run as reset_probe
from v100_native_relation_evaluation.inference import restore
from v112_fresh_head_evaluation.budget import Budget

from .common import ASSETS, BASE, checked, read, seeds
from .renderer import worker


def guard_current(current, dest, row, prediction):
    state = np.load(dest / 'initial_sim_state.npy', allow_pickle=False)
    actual = dict(image_sha256=hash_array(current.image), wrist_sha256=hash_array(current.wrist_image),
                  proprio_sha256=hash_array(current.proprio), instruction=current.instruction,
                  post_warmup_simulator_state_sha256=hash_array(state))
    expected = read(row['case']['canonical_start_reference'])
    action_sha = hash_array(prediction)
    passed = actual == expected and action_sha == row['old_first_action_sha256']
    write(dest / 'start_guard.json', dict(passed=passed, actual=actual, expected=expected,
        first_predicted_action_sha256=action_sha, expected_first_predicted_action_sha256=row['old_first_action_sha256']))
    assert passed, 'Reset state, first observation or initial 8-action prediction differs from incumbent'


def trial(policy, renderer, pipe, row, dest):
    reset = policy.reset()
    write(dest / 'reset.json', reset)
    case = row['case']
    pipe.send(('trial', case['spec'], str(dest)))
    start = last = time.monotonic()
    calls = 0
    with (dest / 'action_trace.jsonl').open('x') as trace:
        while True:
            if pipe.poll(.25):
                event, *value = pipe.recv()
                if event == 'action':
                    current, seed = value
                    assert seed == 7 and policy.calls == calls
                    video_seed, action_seed = seeds(calls)
                    tick = time.perf_counter()
                    predicted = policy.runtime.predict_action(current, video_seed)
                    torch.cuda.synchronize()
                    assert predicted.shape == (8, 7) and np.isfinite(predicted).all()
                    if calls == 0:
                        guard_current(current, dest, row, predicted)
                    trace.write(json.dumps(dict(chunk=calls, first_executed_step=4*calls,
                        video_seed=video_seed, action_seed=action_seed, predicted_sha256=hash_array(predicted),
                        resident_policy_seconds=time.perf_counter()-tick))+'\n')
                    trace.flush()
                    pipe.send(('actions', predicted[:4].copy()))
                    calls += 1
                    policy.calls = calls
                    last = time.monotonic()
                elif event == 'result':
                    result, = value
                    assert result['status'] == 'completed' and (result['steps']+3)//4 == calls
                    return dict(result, resident_model_chunks=calls, actor_elapsed_seconds=time.monotonic()-start)
                elif event == 'error':
                    raise RuntimeError(value[0])
                else:
                    raise RuntimeError(f'Unexpected renderer event {event}')
            if not renderer.is_alive() or time.monotonic()-last > 180:
                raise RuntimeError('Renderer stopped communicating, no policy outcome imputed')


def main():
    parser = ArgumentParser()
    parser.add_argument('--shard', type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    alloc = allocation()
    job = os.environ['SLURM_JOB_ID']
    plan, original = checked()
    admission = read(BASE / 'admission.json')
    assert admission['acquisition']['passed'] and admission['identity_sha256'] == plan['identity_sha256']
    scope = plan['cases'][20*args.shard:20*(args.shard+1)]
    assert len(scope) == 20
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    ASSETS.mkdir(parents=True, exist_ok=True)
    budget = Budget(BASE, ASSETS, limit=plan['shared_storage_limit_bytes'], per_case=plan['per_trial_reservation_bytes'], max_active=1)
    with claim(BASE, 'four', args.shard):
        out = BASE / 'evaluation/four' / f'shard{args.shard}'
        out.mkdir(parents=True, exist_ok=False)
        path = out / 'status.json'
        status = dict(status='running', UTC=now(), GPU_job=job, node=alloc['NodeList'],
                      shard=args.shard, plan_sha256=plan['identity_sha256'], results=[])
        write(path, status)
        try:
            status['renderer_preflight'] = reset_probe(ASSETS / 'preflight' / job, original)
            rt, contract, model = restore(out / 'deployment', 'none')
            assert model['sha256'] == plan['baseline_checkpoint_sha256']
            assert contract['original_native784_retained'] and not contract['online_teacher']
            status['checkpoint_sha256'] = model['sha256']
            policy = NativePolicy(rt)
            context = multiprocessing.get_context('spawn')
            for suite in ('clean', 'plus'):
                parent, child = context.Pipe()
                folder = ASSETS / 'rollouts' / suite
                folder.mkdir(parents=True, exist_ok=True)
                renderer = context.Process(target=worker, args=(child, suite, str(out/suite), policy.name))
                renderer.start()
                child.close()
                try:
                    for row in (r for r in scope if r['case']['suite'] == suite):
                        key = row['case']['case_id']
                        dest = folder / key
                        assert not dest.exists()
                        with budget.trial('four_' + key):
                            dest.mkdir()
                            outcome = trial(policy, renderer, parent, row, dest)
                            outcome.update(case_id=key, plan_sha256=plan['identity_sha256'], replan_steps=4,
                                           trained_checkpoint_sha256=model['sha256'], GPU_job=job)
                            write(dest / 'metadata.json', outcome)
                        status['results'].append(dict(case_id=key, metadata=str(dest/'metadata.json'),
                                                      success=outcome['success'], steps=outcome['steps']))
                        write(path, status)
                        print('REPLAN4', key, outcome['success'], outcome['steps'], flush=True)
                finally:
                    if renderer.is_alive():
                        try:
                            parent.send(('stop',))
                        except (BrokenPipeError, EOFError):
                            pass
                        renderer.join(5)
                    if renderer.is_alive():
                        renderer.terminate()
                        renderer.join(5)
                    parent.close()
            assert len(status['results']) == 20
            status['status'] = 'completed'
        except Exception:
            status.update(status='infrastructure_error', error=traceback.format_exc(), no_outcome_imputed=True)
            raise
        finally:
            write(path, dict(status, finished_UTC=now()))


if __name__ == '__main__':
    main()
