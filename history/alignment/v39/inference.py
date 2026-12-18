"""Keep the action-visible projector while removing the loss-only teacher."""
from pathlib import Path

from v6.checkpoint import load
from v33.common import write
from .runtime import Runtime, ARMS
from .train import plan


def restore(out, arm, checkpoint, expected_step):
    assert arm in ARMS
    identity = plan()
    runtime = Runtime(out, arm, 0, inference=True)
    runtime.initialization['v39_plan_sha256'] = identity['identity_sha256']
    write(Path(out) / 'initialization.json', runtime.initialization)
    state = load(checkpoint, runtime)
    assert state['step'] == expected_step
    count = len(state['parameters'])
    assert count == 529
    assert sum(name.startswith('alignment_projector.') for name in state['parameters']) == 4
    del state
    assert runtime.teacher is None
    assert runtime.model.alignment_projector[1].weight.shape == (768, 2048)
    assert runtime.model.action_model.bridge.input[1].weight.shape == (256, 768)
    assert runtime.initialization['action_parameters'] == 166957320
    runtime.model.eval().requires_grad_(False)
    contract = dict(arm=arm, strict_restored_tensors=count, checkpoint_step=expected_step,
        label_teacher_absent=True, online_encoder_retained=False,
        alignment_projector_retained=True, projector_is_action_input=True,
        action_initialization='fresh native full head with shared768-coordinate memory',
        original_normalization=True, future_labels_accepted=False,
        action_cross_layers=8, memory_layers=[0, 4, 8, 12, 15, 19, 23, 27],
        required_projector_tensor_count=4)
    write(Path(out) / 'inference_contract.json', contract)
    return runtime, contract
