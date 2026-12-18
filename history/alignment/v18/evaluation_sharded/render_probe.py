"""Check every reordered first observation/state; execute zero policy actions."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import time

from v18.training_common import ROOT, HERE as BASE, load_plan, read, sha, digest
from v18.teacher_contract import allocation

HERE = Path(__file__).resolve().parent


class InitialObservationCaptured(RuntimeError):
    pass


def probe_server(pipe, suite, root, mode):
    # Keep the real original evaluation setup, 10 warmup steps, RGB/proprio conversion.
    from v3 import evaluate as original
    class CaptureProxy(original.Proxy):
        def action(self, current, seed):
            assert seed == 7
            pipe.send(('captured', dict(image_sha256=hashlib.sha256(current.image.tobytes()).hexdigest(),
                      wrist_sha256=hashlib.sha256(current.wrist_image.tobytes()).hexdigest(),
                      proprio_sha256=hashlib.sha256(current.proprio.tobytes()).hexdigest(), instruction=current.instruction)))
            raise InitialObservationCaptured('Expected initialization-only probe; no policy action was generated or applied')
    original.Proxy = CaptureProxy
    if suite == 'plus':
        import evaluate_plus as module
        original_run = module.run
        def capture_run(policy, spec, dest, record_video=True):
            try:
                return original_run(policy, spec, dest, record_video=False)
            except InitialObservationCaptured:
                return dict(status='expected_initial_observation_capture', policy_actions=0, steps=0, success=None)
        module.run = capture_run
    else:
        import run_diagnostic as module
        original_run = module.rollout
        def capture_run(policy, instruction, dest, initialization_seed=7, init_state_id=0, record_video=True):
            try:
                return original_run(policy, instruction, dest, initialization_seed=initialization_seed,
                                    init_state_id=init_state_id, record_video=False)
            except InitialObservationCaptured:
                return dict(status='expected_initial_observation_capture', policy_actions=0, steps=0, success=None)
        module.rollout = capture_run
    from v3.formal_render import render_server
    render_server(pipe, suite, root, mode)


def main():
    allocation(); training = load_plan(); plan = read(HERE / 'render_probe_plan.json')
    assert digest({k: v for k, v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    for name, expected in plan['sources'].items(): assert sha(ROOT / name) == expected, name
    target = HERE / 'render_probe_summary.json'; assert not target.exists()
    import multiprocessing
    import numpy as np
    import torch
    from v7.evaluate import shared_suite
    torch.set_num_threads(8)
    context = multiprocessing.get_context('spawn'); rows = []
    reference = ROOT / 'alignment/v16/outputs/native_eval5000_attempt0/native_official_aug/seed0'
    started = time.monotonic()
    for shard in range(4):
        out = BASE / 'outputs/shard_initial_probe_attempt0' / f'shard{shard:02d}'; out.mkdir(parents=True, exist_ok=True)
        cases = [c for i, c in enumerate(training['evaluation_cases']) if i % 4 == shard]
        for suite in ['clean', 'plus']:
            selected = [c for c in cases if c['suite'] == suite]; folder = shared_suite(out, suite)
            parent, child = context.Pipe()
            process = context.Process(target=probe_server, args=(child, suite, str(folder), 'native_theia_current'))
            process.start(); child.close()
            try:
                for case in selected:
                    dest = folder / case['case_id']; dest.mkdir(exist_ok=False)
                    parent.send(('trial', case['spec'], str(dest)))
                    assert parent.poll(180), ('No initial capture', shard, case['case_id'])
                    kind, value = parent.recv(); assert kind == 'captured', (kind, value)
                    (dest / 'first_input_probe.json').write_text(json.dumps(value, indent=2) + '\n')
                    assert parent.poll(180); kind, terminal = parent.recv()
                    assert kind == 'result' and terminal['status'] == 'expected_initial_observation_capture', (kind, terminal)
                    assert terminal['policy_actions'] == terminal['steps'] == 0 and terminal['success'] is None
                    prior = reference / suite / case['case_id']
                    expected = read(prior / 'first_input.json')
                    state = np.load(dest / 'initial_sim_state.npy'); previous = np.load(prior / 'initial_sim_state.npy')
                    assert np.array_equal(state, previous), ('Initial physics changed by ordering', case['case_id'])
                    assert value == expected, ('Initial RGB/proprio/instruction changed by ordering', case['case_id'])
                    assert np.load(dest / 'actions.npy').size == 0
                    underlying = read(dest / 'metadata.json')
                    assert underlying['steps'] == 0 and underlying['success'] is None
                    assert any('InitialObservationCaptured' in x for x in underlying['exceptions'])
                    row = dict(shard=shard, case_id=case['case_id'], suite=suite,
                               initial_physics_exact=True, initial_RGB_proprio_instruction_exact=True,
                               policy_actions=0, expected_probe_termination=True, assets=str(dest.resolve()))
                    rows.append(row)
                    (dest / 'probe_result.json').write_text(json.dumps(row, indent=2) + '\n')
                    print(json.dumps(row), flush=True)
            finally:
                if process.is_alive(): parent.send(('stop',)); process.join(10)
                if process.is_alive(): process.terminate(); process.join(10)
                parent.close()
    assert len(rows) == len({r['case_id'] for r in rows}) == 40
    result = dict(status='completed_all40_reordered_initial_observations_and_physics_exact',
                  GPU_job=os.environ['SLURM_JOB_ID'], plan_sha256=plan['identity_sha256'],
                  checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-started,
                  cases=rows, expected_capture_terminations=40, policy_actions=0, neural_policy_calls=0, model_weights_loaded=False,
                  new_policy_rollouts=0, goal_achieved=False,
                  scope='First observation after native10 warmup steps only; not whole-trajectory equivalence. Underlying native exception records are intentional first-action interception, preserved and not policy failures. Original renderer/evaluators otherwise unchanged.')
    target.write_text(json.dumps(result, indent=2) + '\n'); print(json.dumps({k: v for k, v in result.items() if k != 'cases'}, indent=2))


if __name__ == '__main__':
    main()
