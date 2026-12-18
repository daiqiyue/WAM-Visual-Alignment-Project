"""Reuse the verified v7 evaluator with explicit v11 runtime/output bindings."""
from argparse import Namespace
from pathlib import Path
import torch
from v7 import evaluate as existing
from v11.runtime import Runtime

BASE = Path(__file__).resolve().parent


def runtime(out, mode, seed=0, inference=False):
    return Runtime(out, mode, seed, inference=inference)


def run():
    existing.BASE = BASE
    existing.PLAN = BASE / 'evidence/control2000_plan.json'
    existing.Runtime = runtime
    native_write = existing.write

    def provenance_write(path, value):
        if path.name == 'metadata.json':
            value.update(source='v11 clean-teacher augmented-student exposed development; not formal/full LIBERO-Plus',
                         teacher_alignment_layer=17)
        native_write(path, value)

    existing.write = provenance_write
    plan = existing.verify_plan()
    assert len(plan['models']) == 1 and len(plan['cases']) == 40
    torch.set_num_threads(8); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    for model in plan['models']:
        existing.evaluate_model(plan, model, Namespace(resume=False))
