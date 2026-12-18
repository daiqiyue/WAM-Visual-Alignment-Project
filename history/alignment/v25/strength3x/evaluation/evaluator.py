"""Preserve native rollout/counter/RNG; strictly restore342 then remove classifier."""
from argparse import Namespace
import inspect
import torch
from v7 import evaluate as native
from v6.checkpoint import load as original_load
from v6.runtime import write as original_write
from v25.strength3x.driver import runtime_factory
from v18.evaluation.evaluator import adapt_native_source
from v18.evaluation_sharded.evaluator import adapt_shard_source
from v24.evaluation.start_guard import guarded_policy
from .common import BASE,EV,MODE,gate,read,selected_plan


def runtime(out,mode,seed=0,inference=False):
    assert mode==MODE and seed==0
    training,old=gate();value,opt=runtime_factory(out,old,training);del opt
    value._v25_audit_out=out
    assert value.teacher is None and not hasattr(value.model,'alignment_projector')
    return value


def checked_load(path,value,optimizer=None):
    assert optimizer is None
    payload=original_load(path,value);assert payload['step']==5000
    own={n:p for n,p in value.model.named_parameters() if p.requires_grad}
    assert len(own)==342 and set(own)==set(payload['parameters'])
    assert all(torch.equal(p.detach().cpu(),payload['parameters'][n]) for n,p in own.items())
    del value.model.domain_alignment_head
    policy={n:p for n,p in value.model.named_parameters() if p.requires_grad}
    assert len(policy)==336 and not any(n.startswith('domain_alignment_head.') for n in policy)
    assert all(torch.equal(p.detach().cpu(),payload['parameters'][n]) for n,p in policy.items())
    head=value.model.action_model.native
    assert not head.action_encoder._forward_pre_hooks and not head.position_embedding._forward_pre_hooks
    for i in range(0,16,2):
        block=head.model.transformer_blocks[i]
        assert not (block.final_dropout if block.final_dropout is not None else block.attn1)._forward_hooks
    original_write(value._v25_audit_out/'checkpoint_restore_exact.json',dict(passed=True,
        checkpoint_step=5000,restored_tensors=342,policy_tensors=336,classifier_tensors_removed=6,
        all_parameters_exact=True,strict_original_initialization_and_sources=True,
        no_added_online_teacher_or_projector=True,domain_classifier_removed=True))
    return payload


def write(path,value):
    if path.name=='metadata.json':
        value.update(source='v25 domain adversarial fixed5000 independent C0; exposed development',
            matched_training_updates=5000,formal_or_reserved=False,released_C0_prior='libero_all',
            post_training='LIBERO-10 only',online_external_teacher=False,
            domain_classifier_removed=True,inference_augmentation=False,
            canonical_start_guard='required before first native policy action')
    original_write(path,value)


def run(shard):
    plan=selected_plan(shard);model=plan['models'][0]
    source=adapt_shard_source(adapt_native_source(inspect.getsource(native.evaluate_model)))
    canonical=read(EV/'references.json')['canonical_starts']
    namespace=dict(vars(native),BASE=BASE,Runtime=runtime,load=checked_load,write=write,
        Policy=guarded_policy(native.Policy,canonical),verify_plan=lambda:selected_plan(shard),shard=shard)
    exec(compile(source,'v25_unchanged_native_body_only_factory_load_path_guard_adapted','exec'),namespace)
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    namespace['evaluate_model'](plan,model,Namespace(resume=False))
