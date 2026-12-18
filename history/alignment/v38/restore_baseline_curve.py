"""Measure all prespecified old baseline checkpoints on the fixed142 windows."""
import json
import os
from pathlib import Path
import torch

from v6.checkpoint import load
from v6.data import Windows
from v6.runtime import Runtime
from v6.train import validate
from v33.common import ROOT, allocation, digest, now, sha, write
from v34 import safe_storage

BASE = ROOT / 'alignment/v38'


def main():
    allocation()
    plan = json.loads((BASE / 'baseline_curve_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected, path
    out = BASE / 'baseline_curve142'
    out.mkdir(exist_ok=False)
    status = dict(status='running', job=os.environ['SLURM_JOB_ID'], plan_sha256=plan['identity_sha256'],
        completed_checkpoints=0, optimizer_updates=0, new_rollouts=0, points=[])
    write(out / 'status.json', status)
    safe_storage.BASE = BASE
    safe_storage.storage_check(5_000_000)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    runtime = Runtime(out, 'multilayer_baseline', 0, inference=True)
    assert runtime.teacher is None
    validation = Windows('validation')
    indices = list(range(142))
    assert len(validation.episodes) == 71
    for checkpoint in plan['checkpoints']:
        path = Path(checkpoint['path'])
        assert sha(path) == checkpoint['sha256']
        payload = load(path, runtime)
        assert payload['step'] == checkpoint['step']
        del payload
        metrics = validate(runtime, validation, indices)
        assert metrics['windows'] == 142 and metrics['episodes'] == 71
        assert [row['sample'] for row in metrics['samples']] == plan['validation_samples']
        assert all(parameter.grad is None for parameter in runtime.model.parameters())
        historical = json.loads(Path(checkpoint['historical20_validation']).read_text())
        lookup = {row['sample']: row['action_loss'] for row in metrics['samples']}
        differences = [abs(lookup[row['sample']] - row['action_loss']) for row in historical['samples']]
        report = dict(step=checkpoint['step'], mean_action_loss=metrics['mean_action_loss'],
            windows=142, episodes=71, checkpoint_sha256=checkpoint['sha256'],
            old20_subset_max_abs_difference=max(differences),
            old20_subset_exact=all(value == 0 for value in differences),
            metrics=metrics, new_rollouts=0, optimizer_updates=0)
        write(out / f"validation_{checkpoint['step']:05d}.json", report)
        assert sha(path) == checkpoint['sha256']
        status['points'].append({k: v for k, v in report.items() if k != 'metrics'})
        status['completed_checkpoints'] += 1
        write(out / 'status.json', status)
        runtime.reference_cache.clear()
        print(json.dumps(status['points'][-1]), flush=True)
    assert status['completed_checkpoints'] == 4
    status.update(status='completed', utc=now(), all_prespecified_points_retained=True,
        checkpoint_files_unchanged=True, scope='fixed-noise action FM only; not closed-loop control or convergence')
    write(out / 'status.json', status)


if __name__ == '__main__':
    main()
