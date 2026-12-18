"""Repeat the independent contact audit using the controller observation channel."""
from contextlib import contextmanager
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import replay as baseline


@contextmanager
def controller_sensor():
    """Capture the exact gripper observation returned by each simulator step."""
    sys.path.insert(0, str(baseline.replay.VENDOR))
    from libero.libero.envs.env_wrapper import ControlEnv

    original_step = ControlEnv.step

    def step(env, action):
        result = original_step(env, action)
        env.audit_gripper_sensor = np.asarray(result[0]['robot0_gripper_qpos'], dtype=np.float32).copy()
        return result

    with patch.object(ControlEnv, 'step', step):
        yield


if __name__ == '__main__':
    with controller_sensor():
        baseline.measure(int(sys.argv[1]), Path(sys.argv[2]), lambda env: env.audit_gripper_sensor)
