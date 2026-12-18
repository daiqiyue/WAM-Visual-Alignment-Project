"""Audit available fixed static-background rollouts against v184."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from v367_clean_static_background import atlas


BASE = atlas.BASE
OUT = BASE / 'development'
ARM = 'static_background'
ANCHOR = BASE.parent / 'v184_query_free_wrist_policy/development'


def block(records):
    return dict(cases=len(records), successes=sum(r['success'] for r in records),
        reference_successes=sum(r['reference_success'] for r in records),
        candidate_only=sum(r['success'] and not r['reference_success'] for r in records),
        reference_only=sum(r['reference_success'] and not r['success'] for r in records),
        edited_trials=sum(r['edited_blocks'] > 0 for r in records),
        first_action_block_unchanged=sum(r['same_first_block'] for r in records),
        full_command_array_unchanged=sum(r['same_entire_array'] for r in records))


def readback(destination):
    registry = atlas.read(OUT / 'registry.json')
    dispatch = atlas.read(OUT / 'dispatch.json')
    arm = dispatch['arms'][ARM]
    plan = atlas.read(OUT / ARM / 'plan.json')
    assert dispatch['registry'] == registry['identity_sha256']
    assert plan['identity_sha256'] == registry['arms'][ARM]['identity_sha256']
    proofs = [ANCHOR / f'verified_shard{i}.json' for i in range(7)]
    reference = {r['case_id']: r for f in proofs for r in atlas.read(f)['rows']}
    assert list(reference) == plan['cases'] and len(reference) == 140
    budget = atlas.read(OUT / ARM / 'budget.json')
    finished = {r['key']: r['job'] for r in budget['history'] if 'finished_ns' in r}
    rows, groups = [], defaultdict(list)
    for index, case in enumerate(plan['cases']):
        old = reference[case]
        if case not in finished:
            continue
        job = arm['jobs'].get(str(index // 20))
        if finished[case] != job:
            continue
        directory = OUT / ARM / 'private_rollouts/rollouts' / old['suite'] / case
        file = directory / 'metadata.json'
        if not file.is_file():
            continue
        current = atlas.read(file)
        if current['status'] != 'completed':
            continue
        assert current['GPU_job'] == job and not current['exceptions']
        assert current['eval_plan_sha256'] == plan['identity_sha256']
        assert all(current[k] == old[k] for k in ('case_id', 'suite', 'category', 'task_index', 'init_state_id',
                                                 'checkpoint_sha256', 'protocol_sha256'))
        assert current['reset_and_all_chunk_seeds_verified']
        previous = Path(old['metadata']).parent
        ca, cb = [atlas.read(d / 'canonical_start_guard.json') for d in (directory, previous)]
        assert ca['passed'] and cb['passed'] and ca['actual'] == cb['actual']
        trace_file = directory / 'external_correction_trace.jsonl'
        trace = [json.loads(line) for line in trace_file.read_text().splitlines()]
        reset = atlas.read(directory / 'reset.json')
        assert reset['counter'] == reset['action_chunk_index'] == reset['reference_cache_entries_after'] == 0
        assert reset['RNG_seed'] == old['policy_seed']
        assert len(trace) == (current['steps'] + 7) // 8 and all(r['chunk'] == j
            and r['policy_seed'] == old['policy_seed'] + j and r['atlas_sha256'] == plan['atlas_sha256']
            for j, r in enumerate(trace))
        f, g = [d / 'actions.npy' for d in (directory, previous)]
        assert atlas.hash_file(g) == old['executed_action_array_sha256']
        candidate, baseline = [np.load(d, allow_pickle=False) for d in (f, g)]
        assert candidate.shape == (current['steps'], 7) and len(candidate) >= 8 and len(baseline) >= 8
        with (directory / 'action_trace.jsonl').open() as stream:
            first = json.loads(stream.readline())
        first_actions = candidate[:8].copy()
        first_actions[:, 6] = first_actions[:, 6] < 0
        assert sha256(first_actions.tobytes()).hexdigest() == first['action_sha256']
        row = dict(case=case, task=old['task_index'], category=old['category'], outcome=current['termination_reason'],
                   success=bool(current['success']), reference_success=bool(old['success']), job=job,
                   first_edited_pixels=trace[0]['changed_external_pixels'],
                   edited_blocks=sum(t['changed_external_pixels'] > 0 for t in trace),
                   same_first_block=bool(np.array_equal(candidate[:8], baseline[:8])),
                   same_entire_array=bool(np.array_equal(candidate, baseline)),
                   metadata_sha256=atlas.hash_file(file), action_file_sha256=atlas.hash_file(f),
                   correction_trace_sha256=atlas.hash_file(trace_file))
        rows.append(row)
        groups[old['category']].append(row)
        if old['suite'] == 'plus':
            groups['OOD'].append(row)
    results = {name: block(rs) for name, rs in groups.items()}
    records = dict(utc=atlas.stamp(), fixed_evaluation_plan=plan['identity_sha256'], actual_completed=len(rows),
                   complete_development=len(rows) == 140, dispatch_status=dispatch['status'], results=results,
                   rows=rows, reference_sources={str(f): atlas.hash_file(f) for f in proofs})
    atlas.write_new(destination, records)
    print(results, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    readback(parser.parse_args().output)
