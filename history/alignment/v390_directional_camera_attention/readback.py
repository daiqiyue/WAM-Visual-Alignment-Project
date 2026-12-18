"""Verify actual completed directional-attention actions against the v184 case registry."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write
from v381_matched_reader_bands.compare import paired


BASE = Path(__file__).resolve().parent
ARM = 'external_to_current_wrist'
READBACK_FIELDS = ('case_id', 'suite', 'category', 'task_index', 'init_state_id', 'checkpoint_sha256', 'protocol_sha256')


def read(path):
    return json.loads(path.read_bytes())


def run(output):
    root = BASE / 'development'
    branch = root / ARM
    dispatch, registry, plan = [read(p) for p in (root / 'dispatch.json', root / 'registry.json', branch / 'plan.json')]
    assert dispatch['registry'] == registry['identity_sha256']
    assert plan['identity_sha256'] == registry['arms'][ARM]['identity_sha256']
    assert plan['recipe_sha256'] == digest(plan['recipe']) and registry['candidate_clean_minimum'] == 19
    assert all(sha(file) == expected for file, expected in plan['sources'].items())
    anchor = BASE.parent / 'v184_query_free_wrist_policy/development'
    refs = [f for i in range(7) for f in read(anchor / f'verified_shard{i}.json')['rows']]
    assert [r['case_id'] for r in refs] == plan['cases']
    budget = read(branch / 'budget.json')
    completed = {str(x['key']): str(x['job']) for x in budget['history'] if 'finished_ns' in x}
    jobs = dispatch['arms'][ARM]['jobs']
    rows = []
    for i, reference in enumerate(refs):
        case = reference['case_id']
        job = jobs.get(str(i // 20))
        if job is None or completed.get(case) != job:
            continue
        current = branch / 'private_rollouts' / 'rollouts' / reference['suite'] / case
        native = Path(reference['metadata']).parent
        meta = read(current / 'metadata.json')
        assert meta['GPU_job'] == job and meta['status'] == 'completed' and not meta['exceptions']
        assert meta['eval_plan_sha256'] == plan['identity_sha256'] and meta['reset_and_all_chunk_seeds_verified']
        assert all(meta[k] == reference[k] for k in READBACK_FIELDS)
        assert read(current / 'camera_recipe.json') == dict(identity=plan['recipe_sha256'], **plan['recipe'])
        actual, expected = (read(p / 'canonical_start_guard.json') for p in (current, native))
        assert actual['passed'] and expected['passed'] and actual['actual'] == expected['actual']
        reset = read(current / 'reset.json')
        assert reset['counter'] == reset['action_chunk_index'] == reset['reference_cache_entries_after'] == 0
        assert reset['RNG_seed'] == reference['policy_seed']
        actions, native_actions = (np.load(p / 'actions.npy', allow_pickle=False) for p in (current, native))
        assert sha(native / 'actions.npy') == reference['executed_action_array_sha256']
        assert actions.shape == (meta['steps'], 7) and np.isfinite(actions).all() and np.isin(actions[:, 6], (-1, 1)).all()
        chunks = [json.loads(line) for line in (current / 'action_trace.jsonl').read_text().splitlines()]
        assert len(chunks) == (len(actions) + 7) // 8
        for index, chunk in enumerate(chunks):
            assert (chunk['video_seed'], chunk['action_seed']) == (reference['policy_seed'] + index, reference['policy_seed'] + index + 1)
            value = actions[8 * index:8 * (index + 1)].copy()
            if len(value) == 8:
                value[:, 6] = value[:, 6] < 0
                assert sha256(value.tobytes()).hexdigest() == chunk['action_sha256']
        rows.append(dict(case=case, task=reference['task_index'], category=reference['category'], job=job,
                         native_success=bool(reference['success']), success=bool(meta['success']),
                         first_action_changed=not np.array_equal(actions[:8], native_actions[:8]),
                         entire_action_array_changed=not np.array_equal(actions, native_actions),
                         actions_sha256=sha(current / 'actions.npy')))
    matched = paired({r['case']: r['native_success'] for r in rows}, {r['case']: r['success'] for r in rows},
                     {r['case']: dict(task=r['task'], category=r['category']) for r in rows}) if rows else {}
    official = root / 'paired.json'
    if official.is_file():
        scores = {r['case_id']: (bool(r['success']), r['executed_action_array_sha256']) for r in read(official)['rows'][ARM]}
        assert scores == {r['case']: (r['success'], r['actions_sha256']) for r in rows}
    assert not output.exists()
    write(output, dict(utc=now(), actual_completed=len(rows), protocol=plan['protocol'], plan=plan['identity_sha256'],
                       matched=matched, rows=rows, final_summary_sha256=sha(official) if official.is_file() else None))
    print(matched, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    run(cli.parse_args().output)
