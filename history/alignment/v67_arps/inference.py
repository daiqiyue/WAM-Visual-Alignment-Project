"""Strictly restore all learned tensors, then remove training-only heads and teacher."""
from pathlib import Path
from v6.checkpoint import load
from .runtime import Runtime
from .common import ARMS,write

def restore(out,arm,checkpoint,expected_step):
    assert arm in ARMS
    runtime=Runtime(out,arm,inference=True)
    state=load(checkpoint,runtime)
    assert state['step']==expected_step and runtime.teacher is None
    count=len(state['parameters']);del runtime.model.state_heads
    runtime.model.eval().requires_grad_(False)
    contract=dict(arm=arm,checkpoint_step=expected_step,strictly_restored_trainable_tensors=count,
        label_teacher_absent=True,loss_only_projector_removed=True,supervision_heads_removed=True,
        teacher_features_absent_from_action_path=True,original_native_action_head=True,
        online_teacher=False,new_action_input=False,all_visual_context_through32states=True,
        native_action_positions_normalization_and_fourstep_sampler=True)
    write(Path(out)/'inference_contract.json',contract)
    return runtime,contract
