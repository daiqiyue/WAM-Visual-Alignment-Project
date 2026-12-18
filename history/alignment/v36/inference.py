"""Strict inference construction without dropping actor-consumed projections."""
from pathlib import Path
import json

from v6.checkpoint import load
from v7.runtime import WarmRuntime as BaselineRuntime
from v10.runtime import WarmRuntime as TheiaRuntime
from v33.common import ROOT, write
from .runtime import Runtime, SOURCES

BASE = ROOT / 'alignment/v36'
ARMS = ('baseline5000', 'patch5000', *SOURCES)


def construct(out, arm, qualification=False):
    assert arm in ARMS
    if arm == 'baseline5000':
        return BaselineRuntime(out, 'warm_baseline', 0, inference=True)
    if arm == 'patch5000':
        return TheiaRuntime(out, 'warm_theia', 0, inference=True, alignment_layer=17)
    runtime = Runtime(out, arm, 0, inference=True)
    if qualification:
        plan = json.loads((BASE / 'training_qualification_plan.json').read_text())
        runtime.initialization.update(v36_qualification_variant=arm,
            v36_qualification_plan_sha256=plan['identity_sha256'])
    else:
        plan = json.loads((BASE / 'training_plan.json').read_text())
        runtime.initialization.update(v36_pilot_plan_sha256=plan['identity_sha256'],
                                      v36_prelocked_endpoint=5000)
    write(Path(out) / 'initialization.json', runtime.initialization)
    return runtime


def finish_loading(runtime, arm):
    """Call only after strict delta loading, while trainable names still match."""
    assert runtime.teacher is None
    if arm == 'distilled_current':
        assert hasattr(runtime.model, 'alignment_projector')
        assert runtime.online_encoder is None
    else:
        if hasattr(runtime.model, 'alignment_projector'):
            del runtime.model.alignment_projector
    if arm == 'online_current':
        assert runtime.online_encoder is not None
        assert not any(p.requires_grad for p in runtime.online_encoder.model.parameters())
    runtime.model.eval().requires_grad_(False)
    return dict(arm=arm, label_teacher_absent=True,
        online_encoder_retained=arm == 'online_current',
        alignment_projector_retained=hasattr(runtime.model, 'alignment_projector'),
        action_readout_retained=hasattr(runtime.model, 'current_semantic_readout'),
        future_labels_accepted=False)


def restore(out, arm, checkpoint, expected_step, qualification=False):
    runtime = construct(out, arm, qualification=qualification)
    payload = load(checkpoint, runtime)
    assert payload['step'] == expected_step
    count = len(payload['parameters'])
    del payload
    contract = finish_loading(runtime, arm)
    contract.update(strict_restored_tensors=count, checkpoint_step=expected_step)
    write(Path(out) / 'inference_contract.json', contract)
    return runtime, contract
