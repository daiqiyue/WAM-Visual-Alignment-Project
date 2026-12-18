"""Use the existing verified raw-memory deployment paths at the new locked step."""
from v37.inference import restore as restore_baseline
from v38.inference import restore as restore_theia
from .train import ARMS


def restore(out, arm, checkpoint, expected_step):
    assert arm in ARMS and expected_step == 50000
    implementation = restore_baseline if arm == 'scratch_baseline' else restore_theia
    runtime, contract = implementation(out, arm, checkpoint, expected_step)
    assert contract['label_teacher_absent'] and not contract['alignment_projector_retained']
    return runtime, contract
