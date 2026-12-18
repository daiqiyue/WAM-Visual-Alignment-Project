"""Freeze the whole missing checkpoint list and metric before GPU measurement."""
import json
from pathlib import Path
from v33.common import ROOT, digest, now, sha, write

BASE = ROOT / 'alignment/v38'


def main():
    destination = BASE / 'baseline_curve_plan.json'
    assert not destination.exists()
    origin = ROOT / 'alignment/v6/outputs/adequacy5000_attempt0/multilayer_baseline/seed0'
    checkpoints = []
    for step in [1000, 2000, 2500, 3500]:
        path = origin / f'step_{step:05d}_locked.pt'
        historical = origin / f'validation_{step:05d}.json'
        assert path.is_file() and historical.is_file()
        checkpoints.append(dict(step=step, path=str(path), sha256=sha(path),
            historical20_validation=str(historical), historical20_validation_sha256=sha(historical)))
    reference = ROOT / 'alignment/v37/outputs/baseline10000_attempt0/multilayer_baseline/seed0/validation_05000.json'
    metrics = json.loads(reference.read_text())
    assert metrics['windows'] == 142 and metrics['episodes'] == 71
    training = json.loads((BASE / 'training_plan.json').read_text())
    sources = dict(training['sources'])
    for path in ['alignment/v38/restore_baseline_curve.py', 'alignment/v38/prepare_baseline_curve.py',
                 'alignment/v38/restore_baseline_curve.sbatch']:
        sources[path] = sha(ROOT / path)
    plan = dict(created_utc=now(), checkpoints=checkpoints, sources=sources,
        validation_samples=[row['sample'] for row in metrics['samples']],
        existing5000_validation=str(reference), existing5000_validation_sha256=sha(reference),
        metric='same fixed-noise actionFM on all142 episode-disjoint windows; video-validation unavailable',
        selection='all four missing saved baseline checkpoints, not selected using their new scores',
        preserve='all measured points and historical20-window subset comparison, regardless of direction',
        optimizer_updates=0, new_rollouts=0, shared_storage_cap_bytes=400000000000)
    plan['identity_sha256'] = digest(plan)
    write(destination, plan)
    print(json.dumps(dict(status='locked; no GPU measurements yet', plan_sha256=plan['identity_sha256'],
        checkpoint_steps=[checkpoint['step'] for checkpoint in checkpoints])), flush=True)


if __name__ == '__main__':
    main()
