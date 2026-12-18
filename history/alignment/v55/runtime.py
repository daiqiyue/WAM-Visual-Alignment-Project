"""Identical warm-native policy; attention observations add no parameters."""
from pathlib import Path
from v50.runtime import Runtime as NativeRuntime
from .common import ARMS, plan, write


class Runtime(NativeRuntime):
    def __init__(self, out, mode='warm_theia', seed=0, arm='point_control', inference=False):
        assert arm in ARMS
        identity = plan()
        super().__init__(out, mode, seed, inference=inference, arm='control')
        self.v55_arm = arm
        self.v55_attention_weight = identity['attention_weight']
        self.initialization.update(
            v55_plan_sha256=identity['identity_sha256'], v55_arm=arm,
            v55_attention_weight=identity['attention_weight'],
            v55_extra_policy_parameters=0, v55_teacher_target_in_actor_input=False)
        write(Path(out) / 'initialization.json', self.initialization)
