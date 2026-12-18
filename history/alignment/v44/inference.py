"""Restore warm delta branch; remove loss-only teacher and projector."""
from pathlib import Path
from v6.checkpoint import load
from .runtime import Runtime
from .common import write

ARMS = ('delta',)


def restore(out, arm, checkpoint, expected_step):
    assert arm == 'delta'
    runtime = Runtime(out, inference=True, arm=arm)
    state = load(checkpoint, runtime)
    assert state['step'] == expected_step
    count = len(state['parameters']); del state
    assert runtime.teacher is None
    del runtime.model.alignment_projector
    runtime.model.eval().requires_grad_(False)
    contract = dict(arm=arm, checkpoint_step=expected_step, strict_restored_tensors=count,
        label_teacher_absent=True, alignment_projector_retained=False,
        teacher_difference_normalization_loss_only=True, online_teacher=False,
        action_memory='originalH17 base plus eight residualmulti-depth readers',
        original_native_head_base_preserved=True, LoRA_and_readers_restored=True)
    write(Path(out) / 'inference_contract.json', contract)
    return runtime, contract
