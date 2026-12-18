"""Preserve native evaluation body; restore340 parameters then remove loss-only head."""
from argparse import Namespace
import inspect
import json
import torch
from v7 import evaluate as native
from v6.runtime import write as original_write
from v18.student import SemanticRuntime
from v18.driver import configure
from .common import BASE,PLAN,selected_plan
from .deployment import restore_loss_free_policy


def runtime(out,mode,seed=0,inference=False):
    training=json.loads(PLAN.read_text())
    value=configure(SemanticRuntime(out,mode,seed,semantic_weight=training['semantic_weight'],inference=True),training,mode,'full')
    value._v18_audit_out=out;original_write(out/'initialization.json',value.initialization)
    assert value.teacher is None and value.semantic_cache is None
    head=value.model.action_model.native
    assert not head.action_encoder._forward_pre_hooks and not head.position_embedding._forward_pre_hooks
    for i in range(0,16,2):
        block=head.model.transformer_blocks[i]
        assert not (block.final_dropout if block.final_dropout is not None else block.attn1)._forward_hooks
    return value


def checked_load(path,value,optimizer=None):
    assert optimizer is None
    return restore_loss_free_policy(path,value,5000)


def write(path,value):
    if path.name=='metadata.json':
        value.update(source='v18 current Theia semantic factor; exposed seed0 development only',
                     matched_training_updates=5000,formal_or_reserved=False,released_C0_prior='libero_all',post_training='LIBERO-10 only',
                     semantic_teacher_current_only=True,online_external_teacher=False,loss_projector_removed=True)
    original_write(path,value)


def adapt_native_source(source):
    replacements={"outputs/control2000_attempt0":"outputs/native_eval5000_attempt0",
        "/'seed0'": """/f'seed{model["training_seed"]}'""",
        "training_seed=0,":"training_seed=model['training_seed'],",
        "seed=0,inference=True":"seed=model['training_seed'],inference=True"}
    for old,new in replacements.items():
        assert source.count(old)==1,(old,source.count(old));source=source.replace(old,new)
    return source


def run(mode,resume=False):
    plan=selected_plan();model=next(m for m in plan['models'] if m['mode']==mode and m['training_seed']==0)
    source=adapt_native_source(inspect.getsource(native.evaluate_model))
    namespace=dict(vars(native),BASE=BASE,Runtime=runtime,load=checked_load,write=write,verify_plan=selected_plan)
    exec(compile(source,'v18_native_evaluation_layout_seed_only_loss_head_removed_before_policy','exec'),namespace)
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    namespace['evaluate_model'](plan,model,Namespace(resume=resume))
