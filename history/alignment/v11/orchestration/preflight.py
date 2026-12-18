"""Execute actual old-control auditing and log analysis before any new rollout."""
import hashlib
import json
from pathlib import Path
from v11.launch import gate
from v11.evaluation import analyze, learning

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    plan = gate('full')
    data = analyze.collect()
    cases, rows, pairs, statuses, hashes = data
    old = [r for r in rows if r['model'] != 'Theia_augmented']
    assert len(old) == 80 and all(r['status'] == 'completed' for r in old)
    matched = [p for p in pairs if p['method'] == 'Self_consistency']
    assert len(matched) == 40 and all(p['paired'] for p in matched)
    analyze.report(*data, destination=BASE / 'evaluation/preflight_snapshot')
    learning.main()
    old_learning = learning.collect()
    assert all(old_learning[2][name]['committed_updates'] == 2000 for name in learning.NAMES[:2])
    files = sorted((BASE / 'evaluation').glob('*.py')) + sorted((BASE / 'evaluation').glob('*.sbatch'))
    files += sorted((BASE / 'orchestration').glob('*.py')) + sorted((BASE / 'orchestration').glob('*.sbatch'))
    evidence = {name: value for name, value in hashes.items() if name.startswith('alignment/v8/')}
    for name, value in old_learning[3].items():
        if name.startswith('alignment/v8/'): evidence[name] = value
    proof = dict(status='passed_actual_control80_and_real_log_plotting',
        training_plan_sha256=plan['identity_sha256'], reused_valid_trials=80,
        old_control_pairs=40, new_rollouts_executed=0, GPU_computation=False,
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in files}, evidence_sha256=evidence)
    (BASE / 'evidence/evaluation_pipeline_preflight.json').write_text(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(dict(status=proof['status'], pinned_sources=len(files), reused_trials=80)))


if __name__ == '__main__': main()
