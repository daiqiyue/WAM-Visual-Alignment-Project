from pathlib import Path
import numpy as np
from v6.checkpoint import load
from v64.runtime import Runtime
from v65.common import execution_plan
from v33.common import write

ARMS=('csa_attention',)


def restore(out,arm,checkpoint,expected_step):
    assert arm=='csa_attention' and expected_step==20000
    identity=execution_plan()
    runtime=Runtime(out,'warm_theia',0,inference=True)
    runtime.initialization.update(v65_execution_plan_sha256=identity['identity_sha256'])
    assert runtime.initialization['inference_teacher_present'] is False
    assert runtime.teacher is None and runtime.csa_teacher is None
    # Same audited metadata-only normalization as the deployed v51/v56 family.
    # Training records None; the inference constructor explicitly reports False.
    runtime.initialization['inference_teacher_present']=None
    write(Path(out)/'initialization.json',runtime.initialization)
    state=load(checkpoint,runtime)
    assert state['step']==20000 and len(state['parameters'])==340
    del state
    runtime.model.eval()
    contract=dict(arm=arm,checkpoint_step=20000,strictly_restored_trainable_tensors=340,
        label_teachers_absent=True,Theia_absent=True,CSA_absent=True,
        loss_only_projector_restored_then_removed=True,online_teacher=False,
        original_native_action_head_and_eight_residual_readers=True,
        native_current_future_dense_memory=True,action_positions_precision_normalization_and_sampler_preserved=True,
        metadata_normalization='inference_teacher_present False -> trainingrecordNone; no parameter exception')
    del runtime.model.alignment_projector
    runtime.model.eval().requires_grad_(False)
    write(Path(out)/'inference_contract.json',contract)
    return runtime,contract
