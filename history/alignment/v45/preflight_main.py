"""CPU index/source/case checks before any full-data training is admitted."""
import json
import os
from pathlib import Path
from v33.common import ROOT, digest, now, sha, write
from v6.data import Windows
from .runtime import BASE
from .main_train import execution_plan, location


def main():
    identity = execution_plan()
    data, validation = Windows('train'), Windows('validation')
    training = {r['episode_index'] for r in data.episodes}; heldout = {r['episode_index'] for r in validation.episodes}
    assert len(training) == 308 and len(heldout) == 71 and not training & heldout
    assert identity['training']['updates'] == 20000 and identity['training']['train_episodes'] == 308
    for target in [5000, 10000, 15000, 20000]:
        assert location(target) == BASE / 'outputs' / f'motion_full{target}_attempt0/warm_theia/seed0'
        assert not location(target).exists(), 'Preserve existing execution; do not restart'
    uniform = json.loads((BASE / 'zero_smoke16_verified.json').read_text())
    positive = json.loads((BASE / 'motion_smoke16_verified.json').read_text())
    assert uniform['status'] == positive['status'] == 'completed'
    assert json.loads((BASE / 'outputs/zero_smoke16_attempt0/warm_theia/seed0/uniform_prefix_exact.json').read_text())['passed']
    cases = identity['evaluation']['cases']
    assert len(cases) == len({c['case_id'] for c in cases}) == 140
    assert sum(c['suite'] == 'clean' for c in cases) == 20
    reference = json.loads((ROOT / 'alignment/v44/reference_pairs.json').read_text())
    assert reference['identity_sha256'] == digest({k: v for k, v in reference.items() if k != 'identity_sha256'})
    assert reference['reference_rows'] == 280
    case_ids = {c['case_id'] for c in cases}
    for arm in ['baseline', 'patch']:
        assert set(reference['references'][arm]) == case_ids
        for row in reference['references'][arm].values():
            assert sha(row['metadata']) == row['metadata_sha256']
    specs = [data.spec(i) for i in range(20000)]
    assert {r['episode_index'] for r in specs} == training
    assert len({r['task_index'] for r in specs}) == 10
    write(BASE / 'main_preflight_completed.json', dict(status='completed', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
        execution_plan_sha256=identity['identity_sha256'], train_episodes=308, validation_episodes=71,
        planned20000_distinct_windows=len({(s['episode_index'], s['frame']) for s in specs}),
        fixed_dev_cases=140, reused_control_records_bound=280, no_Plus_training=True,
        native_paths_verified=True, new_training_updates=0, new_rollouts=0, main_training_not_admitted=True))


if __name__ == '__main__':
    main()
