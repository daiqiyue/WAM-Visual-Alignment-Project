"""Restore every trained tensor before removing the auxiliary semantic head."""
import torch
from v6.checkpoint import load as original_load
from v6.runtime import write


def restore_loss_free_policy(path,value,expected_step):
    state=original_load(path,value);assert state['step']==expected_step
    own={n:p for n,p in value.model.named_parameters() if p.requires_grad}
    assert set(own)==set(state['parameters']) and len(own)==340
    assert all(torch.equal(own[n].detach().cpu(),p) for n,p in state['parameters'].items())
    value.drop_loss_only_head()
    assert value.teacher is None and value.semantic_cache is None and not hasattr(value.model,'theia_projector')
    assert len([p for p in value.model.parameters() if p.requires_grad])==336
    write(value._v18_audit_out/'checkpoint_restore_exact.json',dict(passed=True,checkpoint_step=expected_step,
          all_loaded_trainable_parameters_exact=True,tensors=340,inference_retained_trainable_tensors=336,
          loss_only_head_removed_after_restore=True,inference_no_teacher_or_auxiliary_capture=True))
    return state
