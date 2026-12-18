"""Unchanged native body/adapters/policy; v19 initialization and separate outputs."""
from argparse import Namespace
import inspect
import json
import torch
from v7 import evaluate as native
from v6.runtime import write as original_write
from v18.student import SemanticRuntime
from v19.driver import configure
from v18.evaluation.evaluator import adapt_native_source
from v18.evaluation_sharded.evaluator import adapt_shard_source
from v18.evaluation.deployment import restore_loss_free_policy
from .common import BASE, PLAN, selected_plan


def runtime(out, mode, seed=0, inference=False):
    training = json.loads(PLAN.read_text())
    value = configure(SemanticRuntime(out, mode, seed, semantic_weight=training['semantic_weight'], inference=True), training, mode, 'full')
    value._v18_audit_out = out  # Existing restore function uses this output-only attribute.
    original_write(out / 'initialization.json', value.initialization)
    assert value.teacher is None and value.semantic_cache is None
    head = value.model.action_model.native
    assert not head.action_encoder._forward_pre_hooks and not head.position_embedding._forward_pre_hooks
    for index in range(0, 16, 2):
        block = head.model.transformer_blocks[index]
        assert not (block.final_dropout if block.final_dropout is not None else block.attn1)._forward_hooks
    return value


def checked_load(path, value, optimizer=None):
    assert optimizer is None
    return restore_loss_free_policy(path, value, 5000)


def write(path, value):
    if path.name == 'metadata.json':
        value.update(source='v19 single weight-tenth check; exposed seed0 development only',
                     matched_training_updates=5000, formal_or_reserved=False, released_C0_prior='libero_all',
                     post_training='LIBERO-10 only', semantic_teacher_current_only=True,
                     semantic_weight=json.loads(PLAN.read_text())['semantic_weight'],
                     online_external_teacher=False, loss_projector_removed=True)
    original_write(path, value)


def run(mode, shard, resume=False):
    plan = selected_plan(shard)
    model = next(m for m in plan['models'] if m['mode'] == mode)
    source = adapt_shard_source(adapt_native_source(inspect.getsource(native.evaluate_model)))
    namespace = dict(vars(native), BASE=BASE, Runtime=runtime, load=checked_load, write=write,
                     verify_plan=lambda: selected_plan(shard), shard=shard)
    exec(compile(source, 'v19_native_evaluation_same_verified_v18_body', 'exec'), namespace)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    namespace['evaluate_model'](plan, model, Namespace(resume=resume))
