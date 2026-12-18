"""Descriptive paired action-loss analysis on the fixed10 validation episodes."""
import csv
import datetime
import hashlib
import json
from pathlib import Path
import numpy as np

EXP = Path(__file__).resolve().parents[1]; ROOT = EXP.parents[1]; OUT = EXP / 'budget1000'


def main():
    plan = json.loads((OUT / 'evidence/control1000_plan.json').read_text())
    models = {m['mode']: m for m in plan['models']}
    files = {mode: Path(m['checkpoint']).parent / 'validation_01000.json' for mode, m in models.items()}
    data = {mode: json.loads(file.read_text()) for mode, file in files.items()}
    control = data['memory_consistency']['samples']; method = data['action_readout_consistency']['samples']
    assert len(control) == len(method) == 20 and [r['sample'] for r in control] == [r['sample'] for r in method]
    keys = sorted({r['sample'].split(':')[0] for r in control}); assert len(keys) == 10
    rows = []
    for episode in keys:
        a = [r for r in control if r['sample'].startswith(episode + ':')]
        b = [r for r in method if r['sample'].startswith(episode + ':')]
        assert len(a) == len(b) == 2
        row = dict(episode=episode, windows=2)
        for key in ['action_loss', 'augmented_action_loss']:
            row['control_' + key] = float(np.mean([r[key] for r in a]))
            row['method_' + key] = float(np.mean([r[key] for r in b]))
        rows.append(row)
    selection = np.random.default_rng(20261108).integers(0, 10, size=(20000, 10))
    metrics = {}
    for key in ['action_loss', 'augmented_action_loss']:
        a = np.asarray([r['control_' + key] for r in rows]); b = np.asarray([r['method_' + key] for r in rows])
        difference = (b[selection].mean(1) / a[selection].mean(1) - 1) * 100
        metrics[key] = dict(control_mean=float(a.mean()), method_mean=float(b.mean()),
            relative_change_percent=float((b.mean() / a.mean() - 1) * 100),
            descriptive_episode_resampling_percentile95=np.quantile(difference, [.025, .975]).tolist(),
            improved_episodes=int((b < a).sum()), worsened_episodes=int((b > a).sum()), episodes=10)
    proof = dict(status='completed_CPU_validation_episode_pairing', checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        step=1000, windows=20, episodes=10, seed=20261108, resamples=20000, metrics=metrics,
        scope='fixed10 held-out episodes; does not cover training-seed/unseen-perturbation uncertainty; no OOD-control inference',
        source_sha256={str(file.relative_to(ROOT)): hashlib.sha256(file.read_bytes()).hexdigest() for file in files.values()},
        analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), GPU_used=False)
    target = OUT / 'evidence/validation_episode_pairing.json'; assert not target.exists()
    target.write_text(json.dumps(proof, indent=2) + '\n')
    with (OUT / 'validation_episode_pairing.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps(proof), flush=True)


if __name__ == '__main__': main()
