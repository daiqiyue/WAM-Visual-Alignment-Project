"""Same native340 policy tensors; additional frozen teacher is loss-only."""
from pathlib import Path
from v6.checkpoint import rng
from v34.verify_training import same_values
from v56.runtime import Runtime as NativeRuntime
from v63.execution_batchdim_v2.teacher import BatchDimTeacher
from v63.teacher import precision_flags
from .common import plan, write


class Runtime(NativeRuntime):
    def __init__(self, out, mode='warm_theia', seed=0, inference=False):
        identity = plan()
        super().__init__(out, mode, seed, arm='uniform_attention', inference=inference)
        self.v55_arm = 'motion_attention'
        self.v55_attention_weight = identity['attention_weight']
        self.csa_teacher = None
        if not inference:
            saved, flags = rng(), precision_flags()
            self.csa_teacher = BatchDimTeacher()
            assert same_values(saved, rng()) and flags == precision_flags()
        self.initialization.update(v64_plan_sha256=identity['identity_sha256'],
            v64_arm='csa_attention', v64_extra_policy_parameters=0,
            v64_attention_weight=identity['attention_weight'],
            v64_CSA_teacher_in_actor_input=False)
        write(Path(out) / 'initialization.json', self.initialization)
