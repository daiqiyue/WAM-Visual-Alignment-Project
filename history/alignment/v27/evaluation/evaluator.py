from argparse import Namespace
import inspect
import torch
from v7 import evaluate as native
from v6.checkpoint import load as original_load
from v6.runtime import write as original_write
from v18.evaluation.evaluator import adapt_native_source
from v18.evaluation_sharded.evaluator import adapt_shard_source
from v26.evaluation.revision2.start_guard import guarded_policy
from v27.revision1.train import configured_runtime
from .common import BASE,MODES,EV,REFERENCES,gate,read,selected_plan


def runtime(out,mode,seed=0,inference=False):
    assert mode in MODES and seed==0
    plan,parent=gate();value=configured_runtime(out,mode,'full',plan,parent)
    value._v27_audit_out=out
    assert value.teacher is None and not hasattr(value.model,'alignment_projector')
    assert value.model.action_model.native.dtype==torch.bfloat16
    head=value.model.action_model.native
    assert not head.action_encoder._forward_pre_hooks and not head.position_embedding._forward_pre_hooks
    return value


def checked_load(path,value,optimizer=None):
    assert optimizer is None
    payload=original_load(path,value);assert payload['step']==5000
    own={n:p for n,p in value.model.named_parameters() if p.requires_grad}
    assert set(own)==set(payload['parameters']) and len(own)>336
    assert all(torch.equal(p.detach().cpu(),payload['parameters'][n]) for n,p in own.items())
    bf16=sum(p.numel() for p in own.values() if p.dtype==torch.bfloat16)
    assert bf16==163073544
    original_write(value._v27_audit_out/'checkpoint_restore_exact.json',dict(passed=True,
        tensors=len(own),BF16_base_elements=bf16,checkpoint_step=5000,all_parameters_exact=True,
        strict_original_initialization_and_sources=True,no_added_online_teacher_or_projector=True,
        native_dtype=str(value.model.action_model.native.dtype)))
    return payload


def write(path,value):
    if path.name=='metadata.json':
        value.update(source='v27 full original native action adaptation; seed0 exposed development',
            matched_training_updates=5000,formal_or_reserved=False,released_C0_prior='libero_all',
            post_training='LIBERO-10 only',online_external_teacher=False,
            full_original_native_action_base_trained=True,native_action_IO_BF16=True,
            inference_augmentation=False,canonical_start_guard='before first native policy action')
    original_write(path,value)


def run(mode,shard,resume=False):
    plan=selected_plan(shard);model=next(m for m in plan['models'] if m['mode']==mode)
    source=adapt_shard_source(adapt_native_source(inspect.getsource(native.evaluate_model)))
    canonical=read(REFERENCES)['canonical_starts']
    namespace=dict(vars(native),BASE=BASE,Runtime=runtime,load=checked_load,write=write,
        Policy=guarded_policy(native.Policy,canonical),verify_plan=lambda:selected_plan(shard),shard=shard)
    exec(compile(source,'v27_native_body_unchanged_only_full_parameter_factory_layout_guard','exec'),namespace)
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    namespace['evaluate_model'](plan,model,Namespace(resume=resume))
