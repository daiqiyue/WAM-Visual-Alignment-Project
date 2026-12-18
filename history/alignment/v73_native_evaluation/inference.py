"""No metadata exceptions: strict native-anchor restore, then erase loss modules."""
from pathlib import Path
import torch
from v6.checkpoint import load
from v72_native_anchor.core import Runtime,ARMS
from v33.common import write,sha

def restore(out,arm,checkpoint,expected_step):
    assert arm in ARMS and expected_step in (16,20000)
    runtime=Runtime(out,arm,0,inference=True)
    assert runtime.teacher is None and not hasattr(runtime,'validation_teacher')
    state=load(checkpoint,runtime)
    assert state['step']==expected_step and state['initialization']['arm']==arm
    own=dict(runtime.model.named_parameters());assert len(state['parameters'])==336
    assert all(torch.equal(own[n].detach().cpu(),value) for n,value in state['parameters'].items())
    assert not any('anchor_readout' in n for n in state['parameters'])
    # The inherited initialization.json describes the original warm constructor.
    # The checkpoint/runtime initialization is the full native-anchor contract.
    write(Path(out)/'effective_initialization_from_checkpoint.json',state['initialization'])
    del state
    del runtime.model.anchor_readout
    runtime.model.eval().requires_grad_(False)
    contract=dict(arm=arm,checkpoint_step=expected_step,checkpoint_sha256=sha(checkpoint),
        strict_restored_FP32_trainable_tensors=336,metadata_exceptions=False,
        all_teacher_objects_absent=True,loss_readout_removed=True,online_teacher=False,
        original_native_action_positions_normalization_precision_replanning=True,
        native_dense_current_and_future_noise_memory=True,all_eight_residual_readers_retained=True,
        input='CurrentObservation RGB/wrist/proprio/instruction only; no true future input')
    write(Path(out)/'inference_contract.json',contract)
    return runtime,contract
