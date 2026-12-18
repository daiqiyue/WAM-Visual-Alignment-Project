"""Reuse the verified v7 evaluator with explicit v10 runtime/output bindings."""
from argparse import Namespace
from pathlib import Path
import torch
from v7 import evaluate as existing
from v10.runtime import WarmRuntime

BASE = Path(__file__).resolve().parent


def runtime(out, mode, seed=0, inference=False):
    return WarmRuntime(out, mode, seed, inference=inference, alignment_layer=17)


def run():
    existing.BASE = BASE
    existing.PLAN = BASE / 'evidence/control2000_plan.json'
    existing.Runtime = runtime
    native_write = existing.write

    def provenance_write(path, value):
        if path.name == 'metadata.json':
            value.update(source='v10 Theia-H17 exposed development; not formal/full LIBERO-Plus',
                         teacher_alignment_layer=17)
        native_write(path, value)

    existing.write = provenance_write
    plan = existing.verify_plan()
    assert len(plan['models']) == 1 and len(plan['cases']) == 40
    torch.set_num_threads(8); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    for model in plan['models']:
        existing.evaluate_model(plan, model, Namespace(resume=False))
