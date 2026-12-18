"""Keep the warm-native actor, H17 projector, LoRA, normalization and sampler."""
from pathlib import Path
import torch
from v10.runtime import WarmRuntime
from v6.checkpoint import rng,restore_rng
from v34.verify_training import same_values
from .teachers import Teacher
from .common import BASE,plan,write

class Runtime(WarmRuntime):
    def __init__(self,out,mode='warm_theia',seed=0,inference=False,arm='dinov3'):
        identity=plan();assert arm in ['control','dinov3']
        # In this inherited constructor inference=True only suppresses the
        # loss teacher; all student parameters/modules are constructed identically.
        super().__init__(out,mode,seed,inference=True,alignment_layer=17)
        assert self.initial_head_sha256==identity['initial_action_and_bridge_sha256']
        self.v34_arm='patch';self.v50_arm=arm
        if not inference:
            before=rng()
            try:self.teacher=Teacher(arm,check_reference=arm=='control')
            finally:restore_rng(before)
            assert same_values(before,rng())
        self.initialization.update(v50_plan_sha256=identity['identity_sha256'],v50_arm=arm,
            teacher_kind='ordinaryTheia' if arm=='control' else 'DINOv3_dense_patch',
            only_method_change='frozen patch teacher and its appropriate preprocessing; same student/loss/layer/LR',
            teacher_storage='boundedRAM64;zero target-file writes; no OOD data',inference_teacher_present=False if inference else None)
        write(Path(out)/'initialization.json',self.initialization)
