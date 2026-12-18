"""Unchanged v7 policy/renderer body with new fixed5000 weights and layout."""
from argparse import Namespace
import inspect
import json
import torch
from v7 import evaluate as native
from v7.runtime import WarmRuntime
from v6.checkpoint import load as original_load
from v6.runtime import write as original_write
from v17.driver import configure
from .common import BASE,PLAN,selected_plan


def runtime(out,mode,seed=0,inference=False):
    training=json.loads(PLAN.read_text())
    value=configure(WarmRuntime(out,'warm_baseline',seed,inference=inference),training,mode)
    value._v17_audit_out=out;original_write(out/'initialization.json',value.initialization)
    assert value.teacher is None and not hasattr(value.model,'alignment_projector')
    head=value.model.action_model.native
    assert not head.action_encoder._forward_pre_hooks and not head.position_embedding._forward_pre_hooks
    for i in range(0,16,2):
        block=head.model.transformer_blocks[i]
        assert not (block.final_dropout if block.final_dropout is not None else block.attn1)._forward_hooks
    return value


def checked_load(path,value,optimizer=None):
    state=original_load(path,value,optimizer);assert state['step']==5000
    own={n:p for n,p in value.model.named_parameters() if p.requires_grad}
    assert set(own)==set(state['parameters']) and len(own)==336
    assert all(torch.equal(own[n].detach().cpu(),p) for n,p in state['parameters'].items())
    original_write(value._v17_audit_out/'checkpoint_restore_exact.json',dict(passed=True,checkpoint_step=5000,
        all_loaded_trainable_parameters_exact=True,tensors=336,inference_no_teacher_or_auxiliary_capture=True))
    return state


def write(path,value):
    if path.name=='metadata.json':
        value.update(source='v17 seed replication native official optical augmentation/memory pair; exposed development only',
                     matched_training_updates=5000,formal_or_reserved=False,released_C0_prior='libero_all',post_training='LIBERO-10 only')
    original_write(path,value)


def adapt_native_source(source):
    replacements={"outputs/control2000_attempt0":"outputs/native_eval5000_attempt0",
        "/'seed0'": """/f'seed{model["training_seed"]}'""",
        "training_seed=0,":"training_seed=model['training_seed'],",
        "seed=0,inference=True":"seed=model['training_seed'],inference=True"}
    for old,new in replacements.items():
        assert source.count(old)==1,(old,source.count(old))
        source=source.replace(old,new)
    return source


def run(mode,seed,resume=False):
    plan=selected_plan();model=next(m for m in plan['models'] if m['mode']==mode and m['training_seed']==seed)
    source=inspect.getsource(native.evaluate_model);assert source.count('outputs/control2000_attempt0')==1
    source=adapt_native_source(source)
    namespace=dict(vars(native),BASE=BASE,Runtime=runtime,load=checked_load,write=write,verify_plan=selected_plan)
    exec(compile(source,'v17_native_evaluator_seed_and_layout_only','exec'),namespace)
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    namespace['evaluate_model'](plan,model,Namespace(resume=resume))
