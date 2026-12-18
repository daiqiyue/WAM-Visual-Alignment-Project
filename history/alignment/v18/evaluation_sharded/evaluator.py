"""Reuse the unchanged native policy/evaluation body, with a shard output path."""
from argparse import Namespace
import inspect
import torch
from v7 import evaluate as native
from v18.evaluation.evaluator import runtime, checked_load, write, adapt_native_source
from .common import BASE, selected_plan


def adapt_shard_source(source):
    old = "out=BASE/'outputs/native_eval5000_attempt0'/mode/f'seed{model[\"training_seed\"]}'"
    new = "out=BASE/'outputs/sharded_eval5000_attempt0'/mode/f'seed{model[\"training_seed\"]}'/f'shard{shard:02d}'"
    assert source.count(old) == 1
    return source.replace(old, new)


def run(mode, shard, resume=False):
    plan = selected_plan(shard)
    model = next(m for m in plan['models'] if m['mode'] == mode and m['training_seed'] == 0)
    source = adapt_shard_source(adapt_native_source(inspect.getsource(native.evaluate_model)))
    namespace = dict(vars(native), BASE=BASE, Runtime=runtime, load=checked_load, write=write,
                     verify_plan=lambda: selected_plan(shard), shard=shard)
    exec(compile(source, 'v18_native_evaluation_only_shard_output_path_changed', 'exec'), namespace)
    torch.set_num_threads(8); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
    namespace['evaluate_model'](plan, model, Namespace(resume=resume))
