"""Independently check scored scene-reference trials and their executed commands."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial

from . import development as study


def run():
    read, out = study.read, study.OUT
    registry, schedule = map(read, (study.REGISTRY, out / 'dispatch.json'))
    assert registry['identity_sha256'] == schedule['registry']
    assert registry['identity_sha256'] == digest({k: v for k, v in registry.items() if k != 'identity_sha256'})
    _, protocol = study.endpoint.REFERENCE.checked()
    assert protocol['identity_sha256'] == registry['protocol']
    anchor = study.BASE.parent / 'v184_query_free_wrist_policy/development'
    baseline = {r['case_id']: r for i in range(7) for r in read(anchor / f'verified_shard{i}.json')['rows']}
    assert list(baseline) == [case['case_id'] for case in protocol['cases']]
    before = {case: bool(row['success']) for case, row in baseline.items()}
    lookup = {case: dict(task=row['task_index'], category=row['category']) for case, row in baseline.items()}
    verified = {}
    for arm, spec in registry['arms'].items():
        folder, plan = out / arm, read(spec['path'])
        assert spec['identity_sha256'] == plan['identity_sha256']
        assert all(sha(path) == value for path, value in plan['sources'].items())
        model = dict(arm=arm, step=study.STEP, sha256=plan['point']['receipt']['sha256'])
        reservations = folder / 'budget.json'
        if not reservations.exists():
            verified[arm] = []
            continue
        finished = {entry['key']: str(entry['job']) for entry in read(reservations)['history'] if 'finished_ns' in entry}
        records = []
        for index, case in enumerate(protocol['cases']):
            key = case['case_id']
            job = schedule['arms'][arm]['jobs'].get(str(index // 20))
            if job is None or finished.get(key) != job:
                continue
            directory = folder / 'private_rollouts/rollouts' / case['suite'] / key
            meta = read(directory / 'metadata.json')
            assert meta['GPU_job'] == job and meta['eval_plan_sha256'] == plan['identity_sha256']
            row = check_trial(directory, case, model, plan['protocol'], require_v94_observer=False)
            r = baseline[key]
            assert all(row[field] == r[field] for field in study.endpoint.IDENTITY)
            previous = Path(r['metadata']).parent
            assert read(previous / 'canonical_start_guard.json')['actual'] == read(directory / 'canonical_start_guard.json')['actual']
            steps = np.load(directory / 'actions.npy', allow_pickle=False)
            trace = [json.loads(line) for line in (directory / 'action_trace.jsonl').read_text().splitlines()]
            for i, event in enumerate(trace):
                commands = steps[i * 8:(i + 1) * 8].copy()
                if len(commands) == 8:
                    commands[:, 6] = commands[:, 6] < 0
                    assert sha256(commands.tobytes()).hexdigest() == event['action_sha256']
            row.update(job=job, full_command_blocks_verified=len(steps) // 8,
                       first_commands_changed=not np.array_equal(steps[:8], np.load(previous / 'actions.npy', allow_pickle=False)[:8]))
            records.append(row)
        verified[arm] = records
    outcomes = {arm: {r['case_id']: bool(r['success']) for r in rows} for arm, rows in verified.items()}
    comparisons = {f'{arm}_versus_v184': study.paired(before, rows, lookup) for arm, rows in outcomes.items()}
    comparisons['cross_scene_versus_same_scene'] = study.paired(outcomes['same_scene'], outcomes['cross_scene'], lookup)
    counts = {arm: len(rows) for arm, rows in verified.items()}
    report = dict(utc=now(), source_registry=registry['identity_sha256'], completed=counts, comparisons=comparisons,
                  matched_exposed_development=True, source_checkpoint_steps=study.STEP, rows=verified)
    label = '_'.join(f'{count:03d}' for count in counts.values())
    path = study.BASE / f'verified_prefix_{label}.json'
    if not path.exists() and sum(counts.values()):
        write(path, report)
    print('SCENE_ENDPOINT_ACTUAL_PREFIX', counts, {arm: {k: (v['reference_success'], v['candidate_success'], v['cases'])
                                                         for k, v in groups.items()} for arm, groups in comparisons.items()},
          path, flush=True)


if __name__ == '__main__':
    run()
