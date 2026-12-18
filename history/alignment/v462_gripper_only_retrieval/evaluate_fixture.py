"""Exercise the actual direct-evaluation adapter without a simulator or GPU."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v33.common import sha, write

from . import evaluate


class Runtime:
    def predict_action(self, _observation, _seed):
        result = np.zeros((8,7),dtype=np.float64)
        result[:,6] = 1
        return result


class BasePolicy:
    def __init__(self,runtime,_arm):
        self.runtime = runtime
        self.dest = None
        self.case_id = None
        self.calls = 0
        self.ipc_preflight_active = False

    def action(self, observation, seed):
        output = self.runtime.predict_action(observation,seed+self.calls)
        self.calls += 1
        return output


class Gripper:
    def __init__(self):
        self.calls = []

    def commands(self, observation, seed, native, first):
        self.calls.append((seed,first))
        output = native(observation,seed)
        output[:,6] = 0
        return output, dict(decision=dict(similarity=.3,active=True),native_gripper=[1]*8,candidate_gripper=[0]*8)


def run():
    receipt = dict(plan='fixture',scores={'test-case':.3,**{str(i):0 for i in range(139)}},fixtures=list(range(6)))
    original = Runtime()
    start = object()
    with TemporaryDirectory() as path:
        folder = Path(path)

        def evaluate_direct(arm,shard):
            assert arm=='matched_gripper' and shard==0
            policy = evaluate.prior.Policy(original,arm)
            policy.ipc_preflight_active = True
            assert (policy.action(start,7)[:,6]==1).all()
            assert not policy.gripper.calls and not list(folder.iterdir())
            policy.ipc_preflight_active = False
            policy.calls, policy.case_id, policy.dest = 0, 'test-case', folder
            for _ in range(2):
                assert not policy.action(start,7)[:,6].any()
            assert policy.gripper.calls==[(7,True),(8,False)]
            rows = [json.loads(line) for line in (folder/'gripper_trace.jsonl').read_text().splitlines()]
            assert [r['seed'] for r in rows]==[7,8]
            assert all(evaluate.array_hash(np.asarray(r['sent']))==r['action_sha256'] for r in rows)
            assert np.all(original.predict_action(start,7)[:,6]==1)

        with (patch.object(evaluate,'BASE_POLICY',BasePolicy),
              patch.object(evaluate,'checked',return_value={'identity_sha256':'fixture'}),
              patch.object(evaluate,'slurm_done'),patch.object(evaluate,'read',return_value=receipt),
              patch.object(evaluate,'controller',side_effect=lambda *_:Gripper()),
              patch.object(evaluate.prior,'score',side_effect=evaluate_direct)):
            evaluate.serve('matched_gripper',0,'fixture-qualified')
    root = Path(__file__).resolve().parent
    path = root/'evaluate_cpu_check.json'
    assert not path.exists()
    write(path,dict(source=sha(root/'evaluate.py'),fixture=sha(Path(__file__)),checked_chunks=2,
                    clean_transport_preflight_unchanged=True,optimizer_updates=0,new_rollouts=0))
    print('DIRECT_GRIPPER_ADAPTER_CPU_FIXTURE_PASSED',flush=True)


if __name__=='__main__':
    run()
