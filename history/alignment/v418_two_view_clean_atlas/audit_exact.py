"""Verify completed JSON action logs without narrowing the archived command precision."""

from pathlib import Path
import sys

import numpy as np

from v33.common import now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done

from .probe import ARMS, BASE, STEPS, checked, history, read, replay


def audit(jobs):
    plan, original, reference = checked(), replay.checked(), history()
    assert len(jobs) == len(plan['cases'])
    records, sources = [], {str(Path(__file__)): sha(Path(__file__))}
    for shard, job in enumerate(jobs):
        slurm_done(job)
        path = BASE / f'GPU_{job}/completed.json'
        data = read(path)
        assert data['plan'] == plan['identity_sha256'] and data['shard'] == shard
        assert data['checkpoint'] == original['source_checkpoint']['receipt']['sha256']
        assert data['optimizer_updates'] == data['scored_rollouts'] == 0
        expected = [(case, step) for case in plan['cases'][str(shard)] for step in STEPS]
        assert [(r['case'], r['step']) for r in data['rows']] == expected
        sources[str(path)] = sha(path)
        for row in data['rows']:
            case, step = row['case'], row['step']
            match = reference[case, step]
            assert row['seed'] == match['first_seed'] and row['physics'] == match['branch_physics_sha256']
            actions = {k: np.asarray(v) for k, v in row['actions'].items()}
            assert set(actions) == set(ARMS) and all(a.shape == (8, 7) and np.isfinite(a).all() for a in actions.values())
            assert sha(match['actions']) == match['actions_sha256']
            native = original['cases'][case]
            assert sha(native['actions']) == native['actions_sha256']
            np.testing.assert_array_equal(actions['matched_clean'], np.load(match['actions'], allow_pickle=False)[:8])
            np.testing.assert_array_equal(actions['native'], np.load(native['actions'], allow_pickle=False)[step:step + 8])
            edits = row['edits']
            assert edits['dual'] == [edits['exterior'][0], edits['wrist'][1]]
            if not edits['wrist'][1]:
                np.testing.assert_array_equal(actions['wrist'], actions['native'])
                np.testing.assert_array_equal(actions['dual'], actions['exterior'])
            if not edits['exterior'][0]:
                np.testing.assert_array_equal(actions['exterior'], actions['native'])
                np.testing.assert_array_equal(actions['dual'], actions['wrist'])
            error = {k: (a[:4] - actions['matched_clean'][:4]) for k, a in actions.items() if k != 'matched_clean'}
            row['metrics'] = {name: dict(xyz=float(np.sqrt(np.mean(e[:, :3] ** 2))),
                                        rotation=float(np.sqrt(np.mean(e[:, 3:6] ** 2))), gripper=int(np.count_nonzero(e[:, 6])))
                              for name, e in error.items()}
            row['task'] = native['case']['task_index']
            records.append(row)
    assert len(records) == len(reference) == 48
    summary = {}
    for step in STEPS:
        rows = [row for row in records if row['step'] == step]
        means = {arm: {metric: float(np.mean([r['metrics'][arm][metric] for r in rows]))
                       for metric in ('xyz', 'rotation', 'gripper')} for arm in ARMS[:-1]}
        delta = np.asarray([row['metrics']['dual']['xyz'] - row['metrics']['native']['xyz'] for row in rows])
        summary[step] = dict(means=means, improved=int((delta < 0).sum()), tied=int((delta == 0).sum()),
                             worsened=int((delta > 0).sum()), both_changed=sum(all(r['edits']['dual']) for r in rows))
    result = dict(utc=now(), plan=plan['identity_sha256'], states=len(records), exact_reference_action_blocks=2 * len(records),
                  failed_fp32_audit=7245241, summary=summary, rows=records, sources=sources, scored_rollouts=0, optimizer_updates=0)
    output = BASE / 'verified.json'
    assert not output.exists()
    write(output, result)
    print('TWO_VIEW_ATLAS_VERIFIED', summary, flush=True)


if __name__ == '__main__':
    audit(sys.argv[1:])
