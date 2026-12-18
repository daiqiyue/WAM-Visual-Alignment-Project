"""Exercise both episode routes and same-seed sampling without a GPU."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from v33.common import sha, write

from .commands import PatchGripper


def run():
    model = SimpleNamespace()
    controller = PatchGripper.__new__(PatchGripper)
    controller.runtime = model
    controller.instructions = {'task prompt':3}
    controller.bank = {3:('descriptors','memory')}
    controller.threshold = .5
    controller.shifted = False
    controller.positions = None
    controller.decision = None
    action_calls, encoded = [], []
    native = np.arange(56,dtype=np.float32).reshape(8,7)
    native[:,6] = 1
    score = {'start':.2,'later':.8,'new_episode':.9}

    def encode(obs):
        encoded.append(obs.name)
        return score[obs.name]

    def select(query, descriptors, shifted=False):
        assert descriptors=='descriptors' and not shifted
        return None, torch.tensor([query])

    def native_predict(obs, seed):
        action_calls.append((obs.name,seed,'native'))
        return native.copy()

    def action(runtime, obs, seed, memory):
        result = runtime.predict_action(obs,seed)
        if memory[0][0,0,0]:
            action_calls[-1] = (obs.name,seed,'matched')
            result[:,:6] *= -.5
            result[:,6] = 0
        return result

    def mix(memory, values, _picked, _positions):
        assert values=='memory'
        edit = memory[0].clone()
        edit[:,0] = 1
        return [edit]

    controller.encode = encode
    controller.probe = SimpleNamespace(retrieval=SimpleNamespace(select=select,mix=mix),
        slots=SimpleNamespace(regional=SimpleNamespace(action=action,memory=lambda *_:[torch.zeros(1,784,1)])))
    def sentinel(*_):
        raise AssertionError('recursed through patched predictor')

    model.predict_action = sentinel
    gpu_rng = torch.tensor([1,4,7],dtype=torch.uint8)
    with patch.object(torch.cuda,'get_rng_state',return_value=gpu_rng):
        for name,seed,first in (('start',7,True),('later',8,False),('new_episode',7,True)):
            obs = SimpleNamespace(instruction='task prompt',name=name)
            result, trace = controller.commands(obs,seed,native_predict,first)
            assert trace['decision']['active'] is (name!='new_episode')
            assert result[:,:6].tobytes() == native[:,:6].tobytes()
            assert np.all(result[:,6] == (name=='new_episode'))
            assert model.predict_action is sentinel
    assert action_calls == [('start',7,'native'),('start',7,'matched'),('later',8,'native'),
                            ('later',8,'matched'),('new_episode',7,'native')]
    assert encoded == ['start','later','new_episode']
    root = Path(__file__).resolve().parent
    receipt = root/'runtime_cpu_check.json'
    assert not receipt.exists()
    write(receipt,dict(command_source=sha(root/'commands.py'),fixture_source=sha(Path(__file__)),
                       action_calls=action_calls,first_observation_reset=True,native_pose_byte_exact=True,
                       predictor_restored=True,new_rollouts=0,optimizer_updates=0))
    print('GRIPPER_RUNTIME_FIXTURE_PASSED',flush=True)


if __name__=='__main__':
    run()
