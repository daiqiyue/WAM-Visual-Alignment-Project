"""Restore the native full-head Theia treatment; auxiliary P is loss-only."""
from pathlib import Path
from v6.checkpoint import load
from v6.runtime import Runtime
from v33.common import write

ARMS = ('full_head_theia',)


def restore(out, arm, checkpoint, expected_step):
    assert arm in ARMS
    runtime = Runtime(out, 'agra_theia', 0, inference=True)
    payload = load(checkpoint, runtime)
    assert payload['step'] == expected_step
    count = len(payload['parameters'])
    assert count == 529
    assert sum(n.startswith('alignment_projector.') for n in payload['parameters']) == 4
    del payload
    assert runtime.teacher is None
    assert runtime.initialization['action_parameters'] == 167287560
    # v38 actor reads raw video states. This is distinct from the v39 P-input
    # architecture, whose inference implementation must retain its projector.
    del runtime.model.alignment_projector
    runtime.model.eval().requires_grad_(False)
    contract = dict(arm=arm, strict_restored_tensors=count, checkpoint_step=expected_step,
        label_teacher_absent=True, online_encoder_retained=False,
        alignment_projector_retained=False, action_reads_raw_video_states=True,
        action_initialization='original v6 fresh full head, own independentTheia lineage',
        original_normalization=True, future_labels_accepted=False,
        action_cross_layers=8, memory_layers=[0,4,8,12,15,19,23,27])
    write(Path(out) / 'inference_contract.json', contract)
    return runtime, contract
