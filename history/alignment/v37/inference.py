"""Restore the preserved full randomly initialized multi-depth action head."""
from pathlib import Path

from v6.checkpoint import load
from v6.runtime import Runtime
from v33.common import write

ARMS = ('scratch_baseline',)


def restore(out, arm, checkpoint, expected_step):
    assert arm in ARMS
    runtime = Runtime(out, 'multilayer_baseline', 0, inference=True)
    payload = load(checkpoint, runtime)
    assert payload['step'] == expected_step
    count = len(payload['parameters'])
    assert count == 525
    del payload
    assert runtime.teacher is None
    assert not hasattr(runtime.model, 'alignment_projector')
    assert runtime.initialization['action_parameters'] == 167287560
    runtime.model.eval().requires_grad_(False)
    contract = dict(arm=arm, strict_restored_tensors=count, checkpoint_step=expected_step,
        label_teacher_absent=True, online_encoder_retained=False,
        alignment_projector_retained=False, action_initialization='original v6 fresh full head',
        original_normalization=True, future_labels_accepted=False,
        action_cross_layers=8, memory_layers=[0, 4, 8, 12, 15, 19, 23, 27])
    write(Path(out) / 'inference_contract.json', contract)
    return runtime, contract
