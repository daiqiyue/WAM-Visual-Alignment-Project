"""Native policy/renderer unchanged; separate calibrated checkpoint/output only."""
from argparse import Namespace
import inspect
import torch
from v7 import evaluate as native
from v7.runtime import WarmRuntime
from v6.runtime import write as native_write
from v12.budget1000.evaluator import checked_load
from v13.driver import configure
from .common import BASE, HERE, read, verify_plan


def runtime(out, mode, seed=0, inference=False):
    plan = read(BASE / 'evidence/plan.json'); assert mode == plan['mode']
    value = configure(WarmRuntime(out, 'warm_baseline', seed, inference=inference), plan)
    value._budget_audit_out = out
    native_write(out / 'initialization.json', value.initialization)
    assert value.teacher is None and not hasattr(value.model, 'alignment_projector')
    head = value.model.action_model.native
    assert not head.action_encoder._forward_pre_hooks and not head.position_embedding._forward_pre_hooks
    for i in range(0, 16, 2):
        block = head.model.transformer_blocks[i]
        assert not (block.final_dropout if block.final_dropout is not None else block.attn1)._forward_hooks
    return value


def write(path, value):
    if path.name == 'metadata.json':
        value.update(source='v13 calibrated readout coefficient, new single-seed development trial',
                     matched_training_updates=1000, formal_or_reserved=False)
    native_write(path, value)


def run(plan):
    assert len(plan['models']) == 1 and len(plan['cases']) == plan['trials_per_model'] == 30
    source = inspect.getsource(native.evaluate_model)
    assert source.count('outputs/control2000_attempt0') == 1
    source = source.replace('outputs/control2000_attempt0', 'outputs/control1000_attempt0')
    namespace = dict(vars(native), BASE=BASE, Runtime=runtime, load=checked_load, write=write,
                     verify_plan=lambda: verify_plan(HERE / 'evidence/evaluation_plan.json'))
    exec(compile(source, 'v13_native_evaluator_layout', 'exec'), namespace)
    torch.set_num_threads(8); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
    namespace['evaluate_model'](plan, plan['models'][0], Namespace(resume=False))
