"""Fixed baseline-only continuation; instrumentation leaves the training core intact."""
from argparse import Namespace
import hashlib
import json
import os
from pathlib import Path
import shutil
import torch
from . import train
from .checkpoint import source_identity
from .data import Windows
from .runtime import BASE, ROOT, write
from .storage import link_checkpoint

PLAN = BASE / 'evidence/adequacy_plan.json'

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def main():
    plan = json.loads(PLAN.read_text())
    assert source_identity() == plan['core_sources']
    assert sha(Path(__file__)) == plan['runner_sha256']
    assert sha(plan['resume_checkpoint']) == plan['resume_checkpoint_sha256']
    out = BASE / 'outputs' / plan['label'] / 'multilayer_baseline/seed0'
    assert not out.exists(), 'Use a distinct attempt rather than overwriting an existing continuation'
    out.mkdir(parents=True)
    write(out / 'continuation_contract.json', plan)
    history = out / 'inherited_measurements'; history.mkdir()
    old = Path(plan['resume_checkpoint']).parent
    for name in ['validation_00000.json', 'validation_00250.json', 'validation_00500.json',
                 'validation_curve.jsonl', 'input_contract.json', 'protocol.json', 'coverage.json']:
        shutil.copyfile(old / name, history / name)

    # Preserve every declared milestone as a hard link before latest.pt is replaced.
    original_save = train.save
    def retained_save(path, runtime, optimizer, step, coverage):
        size = original_save(path, runtime, optimizer, step, coverage)
        if step in plan['retained_checkpoint_steps']:
            alias = Path(path).with_name(f'step_{step:05d}_locked.pt')
            physical = Path(path).resolve().with_name(alias.name)
            if physical.exists():
                # train.run saves the final step twice without another update.
                # Keep the first immutable milestone, verifying exact file content.
                assert sha(physical) == sha(Path(path).resolve())
            else:
                os.link(Path(path).resolve(), physical)
            link_checkpoint(alias, physical)
        return size
    train.save = retained_save

    # Fixed additional validation points use exactly the original 20-window metric.
    original_update = train.update
    validation = None
    def measured_update(runtime, data, item, index, optimizer, weight=.1, diagnostic=False):
        nonlocal validation
        result = original_update(runtime, data, item, index, optimizer, weight, diagnostic)
        if index + 1 in plan['additional_validation_steps']:
            if validation is None:
                validation = Windows('validation')
            indices = []
            for task in range(10):
                episode = next(i for i, ep in enumerate(validation.episodes) if ep['task_index'] == task)
                indices.extend([2 * episode, 2 * episode + 1])
            metrics = train.validate(runtime, validation, indices)
            write(out / f'validation_{index+1:05d}.json', metrics)
            with (out / 'validation_curve.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(step=index+1, **{k:v for k,v in metrics.items() if k!='samples'}))+'\n')
            runtime.reference_cache.clear()
        return result
    train.update = measured_update
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    train.run(Namespace(label=plan['label'], seed=0, updates=5000, small_fit=False,
                        resume=plan['resume_checkpoint'], weight=.1), 'multilayer_baseline')

if __name__ == '__main__':
    main()
