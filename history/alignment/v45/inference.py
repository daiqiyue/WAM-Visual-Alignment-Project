"""Restore every learned tensor, then remove the teacher and loss-only projector."""
from pathlib import Path
from v6.checkpoint import load
from v33.common import write
from .runtime import Runtime

ARMS = ('motion',)


def restore(out, arm, checkpoint, expected_step, main=True):
    assert arm == 'motion'
    runtime = Runtime(out, arm=arm, inference=True)
    if main:
        from .main_train import execution_plan
        runtime.initialization.update(v45_main_execution_plan_sha256=execution_plan()['identity_sha256'])
        write(Path(out) / 'initialization.json', runtime.initialization)
    state = load(checkpoint, runtime)
    assert state['step'] == expected_step and len(state['parameters']) == 340
    assert runtime.teacher is None
    del runtime.model.alignment_projector
    runtime.model.eval().requires_grad_(False)
    contract = dict(arm=arm, checkpoint_step=expected_step, strictly_restored_trainable_tensors=340,
        label_teacher_absent=True, loss_only_projector_removed=True, RGB_weight_computation_absent_from_action_path=True,
        original_native_action_head=True, original_eight_residual_readers=True,
        online_teacher=False, new_action_input=False)
    write(Path(out) / 'inference_contract.json', contract)
    return runtime, contract
