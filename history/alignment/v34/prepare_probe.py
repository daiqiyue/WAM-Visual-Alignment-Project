"""Lock the read-only diagnostic before acquiring measurements."""
import json
from .common import ASSETS, BASE, ROOT, digest, now, sha, storage_check, write


def main():
    assert not (BASE / 'probe_plan.json').exists()
    ASSETS.mkdir(parents=True, exist_ok=True)
    (BASE / 'logs').mkdir(exist_ok=True)
    storage = storage_check(1_000_000_000)
    checkpoint = json.loads((ROOT / 'alignment/v33/evaluation_models.json').read_text())['models']['patch']
    names = ['common.py', 'losses.py', 'test_losses.py', 'probe.py', 'prepare_probe.py', 'run.sbatch']
    sources = {str((BASE / name).relative_to(ROOT)): sha(BASE / name) for name in names}
    for directory in ['alignment/v6', 'alignment/v7', 'alignment/v10', 'alignment/v3', 'alignment/src']:
        for path in (ROOT / directory).glob('*.py'):
            sources[str(path.relative_to(ROOT))] = sha(path)
    plan = dict(created_utc=now(), purpose='training-only local action sensitivity diagnosis',
        training_indices=list(range(20)), checkpoints=['C0', 'patch_2000'],
        checkpoint=dict(path=checkpoint['checkpoint'], sha256=checkpoint['sha256']),
        no_optimizer_updates=True, no_rollouts=True,
        action_noise_offsets=[0, 1000000], video_noise='100000+window index, shared across action noise variants',
        weighting='detached mean over eight memories of per-token action-FM gradient norm; normalize within each time/view; 0.5 uniform + 0.5 sensitivity',
        feasibility=dict(median_noise_Pearson_min=.5, median_normalized_entropy_max=.995,
                         role='numerical gate for one trial, not evidence of OOD benefit'),
        previous_results_exposed=['v3 final', 'v33 140-case protocol'],
        storage=storage, sources=sources)
    plan['identity_sha256'] = digest(plan)
    write(BASE / 'probe_plan.json', plan)
    print(json.dumps(dict(plan_sha256=plan['identity_sha256'], storage=storage)))


if __name__ == '__main__':
    main()
