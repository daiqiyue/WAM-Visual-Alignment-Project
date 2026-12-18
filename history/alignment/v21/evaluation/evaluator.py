"""Unchanged native policy/rollout body and strict336-parameter v21 restoration."""
from argparse import Namespace
import inspect
import torch
from v7 import evaluate as native
from v7.runtime import WarmRuntime
from v6.checkpoint import load as original_load
from v6.runtime import write as original_write
from v21.driver import configure
from v18.evaluation.evaluator import adapt_native_source
from v18.evaluation_sharded.evaluator import adapt_shard_source
from .common import BASE, PLAN, MODES, read, selected_plan


def runtime(out, mode, seed=0, inference=False):
    assert mode in MODES and seed == 0
    # Match the actual training constructor/initialization dictionary exactly.
    # warm_baseline creates no teacher or loss-only projector, including here.
    value = configure(WarmRuntime(out, 'warm_baseline', seed, inference=False),
                      read(PLAN), mode, enabled=True)
    value._v21_audit_out = out
    original_write(out / 'initialization.json', value.initialization)
    assert value.teacher is None and not hasattr(value.model, 'alignment_projector')
    assert not hasattr(value.model, 'theia_projector')
    head = value.model.action_model.native
    assert not head.action_encoder._forward_pre_hooks and not head.position_embedding._forward_pre_hooks
    for index in range(0, 16, 2):
        block = head.model.transformer_blocks[index]
        assert not (block.final_dropout if block.final_dropout is not None else block.attn1)._forward_hooks
    return value


def checked_load(path, value, optimizer=None):
    assert optimizer is None
    payload = original_load(path, value)
    assert payload['step'] == 5000
    own = {n: p for n, p in value.model.named_parameters() if p.requires_grad}
    assert len(own) == 336 and set(own) == set(payload['parameters'])
    assert all(torch.equal(p.detach().cpu(), payload['parameters'][name]) for name, p in own.items())
    assert value.teacher is None and not hasattr(value.model, 'alignment_projector')
    assert not hasattr(value.model, 'theia_projector')
    original_write(value._v21_audit_out / 'checkpoint_restore_exact.json', dict(passed=True,
        tensors=336, checkpoint_step=5000, all_parameters_exact=True,
        strict_original_initialization_and_sources=True, no_loss_only_head_present=True,
        no_added_online_teacher_or_projector=True))
    return payload


def write(path, value):
    if path.name == 'metadata.json':
        value.update(source='v21 optical/background coverage matched pair; seed0 exposed development',
            matched_training_updates=5000, formal_or_reserved=False,
            released_C0_prior='libero_all', post_training='LIBERO-10 only',
            online_external_teacher=False, no_added_encoder_or_projector=True,
            training_target='moving detached clean student actual eight actor memories; weight0 or0.1',
            inference_augmentation=False)
    original_write(path, value)


def run(mode, shard, resume=False):
    plan = selected_plan(shard)
    model = next(m for m in plan['models'] if m['mode'] == mode)
    source = adapt_shard_source(adapt_native_source(inspect.getsource(native.evaluate_model)))
    namespace = dict(vars(native), BASE=BASE, Runtime=runtime, load=checked_load, write=write,
                     verify_plan=lambda: selected_plan(shard), shard=shard)
    exec(compile(source, 'v21_verified_native_body_only_layout_seed_shard_adapters', 'exec'), namespace)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    namespace['evaluate_model'](plan, model, Namespace(resume=resume))
