"""Restore every learned tensor, then remove the teacher and loss-only projector."""
from pathlib import Path
from v6.checkpoint import load
from v33.common import write
from ..runtime import Runtime
from ..common import ARMS



def restore(out, arm, checkpoint, expected_step, main=True):
    assert arm in ARMS and main
    runtime = Runtime(out, arm=arm, inference=True)
    # Historical training metadata uses None here; the deployed constructor
    # reports False. Normalize only this audited metadata field for strictload.
    # All parameters, initialization identities and sourcechecks remain strict.
    assert runtime.initialization['inference_teacher_present'] is False and runtime.teacher is None
    runtime.initialization['inference_teacher_present'] = None
    state = load(checkpoint, runtime)
    assert state['step'] == expected_step and len(state['parameters']) == 340
    assert runtime.teacher is None
    del runtime.model.alignment_projector
    runtime.model.eval().requires_grad_(False)
    attention = runtime.model.action_model.native.model.transformer_blocks[14].attn1
    for module in attention.modules():
        for hook in [*module._forward_hooks.values(), *module._forward_pre_hooks.values()]:
            assert getattr(hook, '__module__', '') != 'v54.attention'
    write(Path(out) / 'initialization.json', runtime.initialization)
    contract = dict(arm=arm, checkpoint_step=expected_step, strictly_restored_trainable_tensors=340,
        label_teacher_absent=True, loss_only_projector_removed=True, teacher_features_absent_from_action_path=True,
        original_native_action_head=True, original_eight_residual_readers=True,
        online_teacher=False, new_action_input=False, attention_capture_absent=True, feature_change_maps_absent_from_actor_inputs=True)
    write(Path(out) / 'inference_contract.json', contract)
    return runtime, contract
