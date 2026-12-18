"""Exercise the direct policy adapter without weights, GPUs or simulation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from . import evaluate


class Runtime:
    def __init__(self):
        self.received = []

    def action_conditioning_pass(self, current, seed):
        return ('native', seed)

    def memories(self, ctx, current):
        return ctx

    def predict_action(self, current, seed):
        cond = self.memories(self.action_conditioning_pass(current, seed), current)
        self.received.append((seed, cond))
        output = np.zeros((8, 7), dtype=np.float32)
        output[:, 0] = .25 if cond[0] == 'envelope' else 0.
        output[:, 6] = 1.
        return output


class Parent:
    def __init__(self, runtime, _arm):
        self.runtime = runtime
        self.calls = 0
        self.dest = None
        self.ipc_preflight_active = False

    def action(self, current, seed):
        action = self.runtime.predict_action(current, seed + self.calls)
        self.calls += 1
        return action


class Conditioner:
    def __init__(self, _runtime, _state):
        self.received = []

    def memories(self, observation, seed):
        self.received.append((observation, seed))
        return {'envelope': ('envelope', seed)}, {'reference_task': 5}


def run():
    contract = {'identity_sha256': 'observed-state-fixture'}
    actual = {'state_index': contract['identity_sha256']}
    cuda_rng = torch.tensor([1, 3, 7], dtype=torch.uint8)
    current = object()
    with TemporaryDirectory() as folder:
        target = Path(folder)

        def run_parent(arm, shard):
            assert arm == evaluate.ARM and shard == 0
            runtime = Runtime()
            policy = evaluate.prior.Policy(runtime, arm)
            policy.dest = target
            policy.ipc_preflight_active = True
            assert not policy.action(current, 7)[:, 0].any()
            assert not policy.teacher.received and not (target/'envelope_trace.jsonl').exists()
            policy.calls = 0
            policy.ipc_preflight_active = False
            for _ in range(2):
                np.testing.assert_array_equal(policy.action(current, 7)[:, 0], np.full(8, .25))
            assert policy.teacher.received == [(current, 7), (current, 8)]
            assert runtime.received == [(7, ('native', 7)), (7, ('envelope', 7)), (8, ('envelope', 8))]
            assert policy.calls == 2
            trace = [json.loads(line) for line in (target/'envelope_trace.jsonl').read_text().splitlines()]
            assert [r['seed'] for r in trace] == [7, 8] and all(r['diagnostics']['reference_task'] == 5 for r in trace)
            for note in trace:
                payload = np.asarray(note['issued'], dtype=np.float32)
                assert note['sent_sha256'] == evaluate.array_hash(payload)
            assert not runtime.predict_action(current, 41)[:, 0].any()
            assert runtime.received[-1] == (41, ('native', 41))

        with (patch.object(evaluate, 'BASE_POLICY', Parent), patch.object(evaluate, 'checked', return_value=actual),
              patch.object(evaluate.index, 'checked', return_value=contract),
              patch.object(torch.cuda, 'get_rng_state', return_value=cuda_rng),
              patch.object(evaluate.conditioner, 'Conditioner', Conditioner),
              patch.object(evaluate.prior, 'score', side_effect=run_parent)):
            evaluate.serve(0)
    print('ENVELOPE_DIRECT_ADAPTER_FIXTURE_PASSED', flush=True)


if __name__ == '__main__':
    run()
