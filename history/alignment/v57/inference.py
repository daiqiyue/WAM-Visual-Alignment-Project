"""Same v34 20k strict recovery, with no optimization or teacher input."""
from v6.checkpoint import load
from v34.common import load_plan as original_plan
from v34.train import build_runtime
from .common import ARMS, write


def restore(out, arm, checkpoint, expected_step):
    assert arm in ARMS and expected_step == 20000
    runtime = build_runtime(out, arm, original_plan('training_plan.json'), inference=True)
    payload = load(checkpoint, runtime)
    assert payload['step'] == expected_step
    restored = len(payload['parameters'])
    del payload
    assert runtime.teacher is None
    if hasattr(runtime.model, 'alignment_projector'):
        del runtime.model.alignment_projector
    runtime.model.eval().requires_grad_(False)
    contract = dict(step=expected_step, strict_restored_trainable_tensors=restored,
                    label_teacher_absent=True, alignment_projector_retained=False,
                    original_actor_and_video_readers_retained=True,
                    sampling='unchanged native4Euler,8x7chunk,replan8; original normalization and future-noise tokens')
    write(out / 'inference_contract.json', contract)
    return runtime, contract
