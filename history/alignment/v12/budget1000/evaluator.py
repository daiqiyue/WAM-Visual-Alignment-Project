"""Native evaluator, layout adaptation only; both policies have1000 updates."""
from argparse import Namespace
import inspect
from pathlib import Path
import torch
from v6.checkpoint import load as original_load
from v6.runtime import write as original_write
from v7 import evaluate as original
from v7.runtime import WarmRuntime
from v8.train import runtime_factory as memory_runtime
from v12.driver import configure

BASE = Path(__file__).resolve().parent


def runtime(out, mode, seed=0, inference=False):
    if mode == 'memory_consistency':
        value = memory_runtime(out, mode, seed)
    else:
        value = configure(WarmRuntime(out, 'warm_baseline', seed, inference=inference), mode)
    value._budget_audit_out = Path(out)
    original_write(out / 'initialization.json', value.initialization)
    assert value.teacher is None and not hasattr(value.model, 'alignment_projector')
    native = value.model.action_model.native
    assert not native.action_encoder._forward_pre_hooks and not native.position_embedding._forward_pre_hooks
    for i in range(0, 16, 2):
        block = native.model.transformer_blocks[i]
        observed = block.final_dropout if block.final_dropout is not None else block.attn1
        assert not observed._forward_hooks
    return value


def checked_load(path, runtime, optimizer=None):
    value = original_load(path, runtime, optimizer)
    assert value['step'] == 1000
    own = {n: p for n, p in runtime.model.named_parameters() if p.requires_grad}
    assert set(own) == set(value['parameters'])
    assert all(torch.equal(own[n].detach().cpu(), p) for n, p in value['parameters'].items())
    original_write(runtime._budget_audit_out / 'checkpoint_restore_exact.json', dict(
        passed=True, checkpoint_step=1000, all_loaded_trainable_parameters_exact=True,
        tensors=len(own), inference_no_teacher_or_auxiliary_capture=True,
        scope='actual CUDA parameter restoration and native IPC repeat-inference; no new optimization'))
    return value


def write(path, value):
    if path.name == 'metadata.json':
        value.update(source='new paired1000 budget-constrained exposed development; not formal/full LIBERO-Plus',
            matched_training_updates=1000, parent_original2000_not_completed=True)
    original_write(path, value)


def run(plan):
    assert len(plan['models']) == 2 and plan['trials_per_model'] == len(plan['cases']) == 30
    assert all(m['step'] == 1000 for m in plan['models'])
    # Keep Policy, renderer, masks, normalization, all seeds/reset logic identical.
    source = inspect.getsource(original.evaluate_model)
    assert source.count('outputs/control2000_attempt0') == 1
    source = source.replace('outputs/control2000_attempt0', 'outputs/matched1000_attempt0')
    namespace = dict(vars(original), BASE=BASE, Runtime=runtime, load=checked_load, write=write)
    exec(compile(source, 'v12_budget1000_layout_only', 'exec'), namespace)
    torch.set_num_threads(8); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
    for model in plan['models']:
        namespace['gc'].collect(); torch.cuda.empty_cache()
        namespace['evaluate_model'](plan, model, Namespace(resume=False))
