"""Exact existing native policy, with augmentation-only initialization metadata."""
from argparse import Namespace
import inspect
from pathlib import Path
import torch
from v7 import evaluate as native
from v8.train import runtime_factory
from v6.runtime import write as native_write
from v12.budget1000.evaluator import checked_load
from v13.orchestration.common import verify_plan

BASE = Path(__file__).resolve().parent


def runtime(out, mode, seed=0, inference=False):
    assert mode == 'augmentation_only'
    value = runtime_factory(out, mode, seed)
    value._budget_audit_out = out
    assert value.teacher is None and not hasattr(value.model, 'alignment_projector')
    return value


def write(path, value):
    if path.name == 'metadata.json':
        value.update(source='existing augmentation-only1000 checkpoint; newly evaluated fixed30 development reference',
                     new_training_updates=0, formal_or_reserved=False)
    native_write(path, value)


def run(plan):
    assert len(plan['models']) == 1 and plan['trials_per_model'] == 30
    source = inspect.getsource(native.evaluate_model)
    assert source.count('outputs/control2000_attempt0') == 1
    source = source.replace('outputs/control2000_attempt0', 'outputs/reference1000_attempt0')
    namespace = dict(vars(native), BASE=BASE, Runtime=runtime, load=checked_load, write=write,
                     verify_plan=lambda: verify_plan(BASE / 'evidence/reference_plan.json'))
    exec(compile(source, 'v13_existing_augmentation_reference_layout', 'exec'), namespace)
    torch.set_num_threads(8); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
    namespace['evaluate_model'](plan, plan['models'][0], Namespace(resume=False))
