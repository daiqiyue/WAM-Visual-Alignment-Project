"""Reuse native control protocol, with original action expert and no hooks."""
from argparse import Namespace
from pathlib import Path
import torch
from v6.runtime import write
from v7 import evaluate as existing
from v7.runtime import WarmRuntime
from v12.driver import configure

BASE = Path(__file__).resolve().parent


def runtime(out, mode, seed=0, inference=False):
    result = configure(WarmRuntime(out, 'warm_baseline', seed, inference=inference), mode)
    write(out / 'initialization.json', result.initialization)
    assert result.teacher is None and not hasattr(result.model, 'alignment_projector')
    native = result.model.action_model.native
    assert not native.action_encoder._forward_pre_hooks and not native.position_embedding._forward_pre_hooks
    for i in range(0, 16, 2):
        block = native.model.transformer_blocks[i]
        observed = block.final_dropout if block.final_dropout is not None else block.attn1
        assert not observed._forward_hooks, 'Training-only readout hook leaked into inference'
    return result


def run():
    existing.BASE = BASE; existing.PLAN = BASE / 'evidence/control2000_plan.json'; existing.Runtime = runtime
    original_write = existing.write

    def provenance(path, value):
        if path.name == 'metadata.json':
            value.update(source='v12 action visual-readout consistency, exposed development subset; not formal/full LIBERO-Plus',
                         no_external_teacher_or_inference_capture=True)
        original_write(path, value)

    existing.write = provenance
    plan = existing.verify_plan()
    assert len(plan['models']) == 1 and len(plan['cases']) == plan['trials_per_model'] in [30, 40]
    torch.set_num_threads(8); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
    existing.evaluate_model(plan, plan['models'][0], Namespace(resume=False))


if __name__ == '__main__': run()
