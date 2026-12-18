"""Native rollout, exact velocity-consistency training identity and pre-action guard."""
from argparse import Namespace
import inspect
import torch
from v7 import evaluate as native
from v21.evaluation.evaluator import runtime as old_runtime, checked_load
from v18.evaluation.evaluator import adapt_native_source
from v18.evaluation_sharded.evaluator import adapt_shard_source
from v6.runtime import write as original_write
from .common import BASE, HERE, MODE, read, selected_plan
from .start_guard import guarded_policy


def runtime(out, mode, seed=0, inference=False):
    value = old_runtime(out, mode, seed, inference)
    training = read(BASE / 'plan.json')
    value.initialization.update(experiment='v24_matched_velocity_consistency',
        v24_plan_sha256=training['identity_sha256'], velocity_weight=training['velocity_weight'],
        velocity_teacher='Moving stop-gradient clean native FM velocity, not executed actions')
    original_write(out / 'initialization.json', value.initialization)
    return value


def write(path, value):
    if path.name == 'metadata.json':
        value.update(source='v24 matched native velocity consistency plus uniform Memory; seed0 exposed development',
            matched_training_updates=5000, formal_or_reserved=False,
            released_C0_prior='libero_all', post_training='LIBERO-10 only',
            online_external_teacher=False, no_added_encoder_or_projector=True,
            velocity_consistency_training_only=True, inference_augmentation=False,
            canonical_start_guard='required before first native policy action')
    original_write(path, value)


def run(shard, resume=False):
    plan = selected_plan(shard)
    model = plan['models'][0]
    assert model['mode'] == MODE
    source = adapt_shard_source(adapt_native_source(inspect.getsource(native.evaluate_model)))
    canonical = read(HERE / 'references.json')['canonical_starts']
    namespace = dict(vars(native), BASE=BASE, Runtime=runtime, load=checked_load, write=write,
        Policy=guarded_policy(native.Policy, canonical), verify_plan=lambda: selected_plan(shard), shard=shard)
    exec(compile(source, 'v24_native_body_same_layout_adapters_pre_action_guard_only', 'exec'), namespace)
    torch.set_num_threads(8); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
    namespace['evaluate_model'](plan, model, Namespace(resume=resume))
