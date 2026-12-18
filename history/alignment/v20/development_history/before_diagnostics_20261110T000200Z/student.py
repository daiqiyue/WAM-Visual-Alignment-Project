"""Same336-parameter native warm reader, with a training-only target-source flag."""
from pathlib import Path
import torch
from v7.train import checked_runtime
from v6.runtime import write

MODE='native_official_memory'


def create_runtime(out,mode,seed=0,fixed_C0_reference=True):
    assert mode==MODE
    # Exactly the donor Memory constructor/parity fixture; its fixture is only an
    # initialization audit. All optimization uses the native v16 training data.
    runtime=checked_runtime(out,'warm_baseline',seed)
    runtime.mode=mode;runtime.fixed_C0_reference=bool(fixed_C0_reference)
    parameters=[(n,p) for n,p in runtime.model.named_parameters() if p.requires_grad]
    assert len(parameters)==336 and all(p.dtype==torch.float32 for _,p in parameters)
    assert runtime.teacher is None and runtime.video_trainable
    assert all(n.startswith('action_model.bridge.') or 'lora_A' in n or 'lora_B' in n for n,_ in parameters)
    runtime.initialization.update(mode=mode,experiment='v20_fixed_C0_target_memory',
        reference_source='frozen C0 H17 repeated8' if fixed_C0_reference else 'moving detached student clean memories',
        released_C0_prior='libero_all',post_training='LIBERO-10 only',
        reference_inputs='typed CURRENT RGB/instruction and same initial future Gaussian seed; never real future',
        action_architecture='unchanged native BF16 C0 action expert plus rank8 attentionLoRA/eight residual readers',
        memory_weight=.1,teacher_projector_added=False,online_external_teacher=False,
        initialization_audit='exact donor v7 checked_runtime fixture only; optimization native v16 windows')
    write(Path(out)/'student_parameter_audit.json',dict(trainable_tensors=336,
        trainable_parameters=sum(p.numel() for _,p in parameters),
        parameters=[dict(name=n,shape=list(p.shape),dtype=str(p.dtype)) for n,p in parameters],
        action_base_frozen=True,video_LoRA_trainable=True,no_new_encoder_or_projector=True))
    write(Path(out)/'initialization.json',runtime.initialization)
    return runtime
