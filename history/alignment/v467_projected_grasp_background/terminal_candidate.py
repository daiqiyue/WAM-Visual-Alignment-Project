"""Read the two terminal candidate shards while the paired shifted arm runs."""

from pathlib import Path

import numpy as np

from v33.common import sha, write
from v463_clean_grasp_target_prior.probe import first_approach

from . import evaluate as e


def gripper_events(issued):
    assert issued.shape[1] == 7 and np.isfinite(issued).all()
    normalized = issued.copy()
    normalized[:, 6] = issued[:, 6] < 0
    # This is an executed open/close command transition, not measured contact.
    first = first_approach(normalized)
    closed = normalized[:, 6] == 0
    next_close = np.flatnonzero(closed[1:] & ~closed[:-1]) + 1
    return dict(first_sustained_close=first, starts_closed=bool(closed[0]), closes=int(len(next_close)),
                executed_steps=len(issued))


def run():
    plan = e.checked()
    e.gate(plan)
    reference = e.clean.baseline.anchor()
    best = {r['case']:r for r in e.read(e.clean.baseline.V398)['rows']}
    rows, sources, discrepancies = [], {}, []
    for shard in e.SHARDS:
        path = e.ROOT / f'arm_task_region_shard{shard}.json'
        doc = e.read(path)
        assert doc['plan'] == plan['identity_sha256'] and doc['results']['shard'] == shard
        assert all(sha(f) == h for f, h in doc['sources'].items())
        assert [r['case'] for r in doc['rows']] == plan['cases'][str(shard)]
        sources[str(path)] = sha(path)
        for r in doc['rows']:
            case = r['case']
            old = reference[case]
            assert r['native'] == bool(old['success'])
            r['v398'] = bool(best[case]['success'])
            if r['success'] != r['native']:
                item = dict(case=case, candidate_success=r['success'], native_success=r['native'],
                            first_changed_step=r['first_changed_command'])
                for arm, meta in (('candidate', r['metadata']), ('native', old['metadata'])):
                    folder = Path(meta).parent
                    issued, guard = (folder / n for n in ('actions.npy', 'canonical_start_guard.json'))
                    assert e.read(guard)['passed']
                    events = gripper_events(np.load(issued, allow_pickle=False))
                    sources[str(issued)] = sha(issued)
                    assert (folder / 'simulator_rollout.mp4').is_file()
                    item[arm] = dict(video=str(folder / 'simulator_rollout.mp4'), commands=events)
                discrepancies.append(item)
            rows.append(r)
    assert len(rows) == len({r['case'] for r in rows}) == 40
    totals = {key:sum(r[key] for r in rows) for key in ('success', 'native', 'v398')}
    out = e.ROOT / 'verified_task_region40.json'
    assert not out.exists()
    write(out, dict(plan=plan['identity_sha256'], scope='40 exposed background cases, candidate vs archived references',
                    totals=totals, sources=sources, rows=rows, outcome_disagreements=discrepancies,
                    shifted_same_structure_complete=False, new_optimizer_updates=0))
    print('TASK_REGION_BACKGROUND_40_VERIFIED', totals, len(discrepancies), flush=True)


if __name__ == '__main__':
    run()
