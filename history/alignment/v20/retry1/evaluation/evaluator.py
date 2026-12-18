"""Native verified rollout body; exact336 restore, no added inference teacher."""
from argparse import Namespace
import inspect
import json
import torch
from v7 import evaluate as native
from v6.runtime import write as original_write
from v6.checkpoint import load as original_load
from v20.retry1.student import create_runtime
from v20.retry1.driver import configure
from v18.evaluation.evaluator import adapt_native_source
from v18.evaluation_sharded.evaluator import adapt_shard_source
from .common import BASE,PLAN,selected_plan


def runtime(out,mode,seed=0,inference=False):
    training=json.loads(PLAN.read_text())
    value=configure(create_runtime(out,mode,seed,fixed_C0_reference=True),training,'full')
    value._v20_audit_out=out;original_write(out/'initialization.json',value.initialization)
    assert value.teacher is None and not hasattr(value.model,'theia_projector') and not hasattr(value.model,'alignment_projector')
    head=value.model.action_model.native
    assert not head.action_encoder._forward_pre_hooks and not head.position_embedding._forward_pre_hooks
    for index in range(0,16,2):
        block=head.model.transformer_blocks[index]
        assert not (block.final_dropout if block.final_dropout is not None else block.attn1)._forward_hooks
    return value


def checked_load(path,value,optimizer=None):
    assert optimizer is None
    payload=original_load(path,value);assert payload['step']==5000
    own={n:p for n,p in value.model.named_parameters() if p.requires_grad}
    assert set(own)==set(payload['parameters']) and len(own)==336
    assert all(torch.equal(p.detach().cpu(),payload['parameters'][name]) for name,p in own.items())
    assert value.teacher is None and not hasattr(value.model,'theia_projector')
    original_write(value._v20_audit_out/'checkpoint_restore_exact.json',dict(passed=True,tensors=336,checkpoint_step=5000,
        no_loss_only_head_present=True,no_added_online_teacher_or_projector=True,all_parameters_exact=True))
    return payload


def write(path,value):
    if path.name=='metadata.json':
        value.update(source='v20 frozen-C0 reference target only; exposed seed0 development',matched_training_updates=5000,
            formal_or_reserved=False,released_C0_prior='libero_all',post_training='LIBERO-10 only',
            training_reference='frozen C0 H17 on CURRENT plus same Gaussian; loss-only',online_external_teacher=False,
            no_added_encoder_or_projector=True)
    original_write(path,value)


def run(mode,shard,resume=False):
    plan=selected_plan(shard);model=next(m for m in plan['models'] if m['mode']==mode)
    source=adapt_shard_source(adapt_native_source(inspect.getsource(native.evaluate_model)))
    namespace=dict(vars(native),BASE=BASE,Runtime=runtime,load=checked_load,write=write,verify_plan=lambda:selected_plan(shard),shard=shard)
    exec(compile(source,'v20_native_same_verified_body', 'exec'),namespace)
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    namespace['evaluate_model'](plan,model,Namespace(resume=resume))

