"""Check the precommitted episode router using already executed source policies."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from v33.common import now, sha, write
from v227_clean_metric_geometry.depth import read
from v326_native_wrist_checkpoint_mix import mix

from . import gate


BASE = gate.BASE
ANCHOR = mix.ANCHOR / 'summary.json'
DONOR = mix.DONOR / 'paired_eval/20000/summary.json'
KEYS = ('case_id', 'category', 'task_index', 'task', 'suite', 'init_state_id', 'policy_seed', 'protocol_sha256')


def cases(path, mode, weight):
    rows = {r['case_id']: r for r in read(path)['rows'] if r['arm'] == mode}
    assert len(rows) == 140 and all(row['checkpoint_sha256'] == weight for row in rows.values())
    return rows


def observe(row):
    path = Path(row['metadata'])
    state = read(path)
    assert state['status'] == 'completed' and not state['exceptions']
    assert bool(state['success']) == bool(row['success']) and sha(path) == row['metadata_sha256']
    assert sha(path.with_name('actions.npy')) == row['executed_action_array_sha256']
    raw = path.with_name('first_current_before_guard.npz')
    guard = read(path.with_name('canonical_start_guard.json'))
    assert guard['passed']
    with np.load(raw, allow_pickle=False) as data:
        return data['image'], str(data['instruction'].item()), guard['actual'], sha(raw)


def run():
    p = gate.checked()
    prior = BASE / 'attempt_7242652/signatures.npz'
    if prior.is_file():
        with (np.load(prior, allow_pickle=False) as before, np.load(gate.BANK, allow_pickle=False) as after):
            assert before.files == after.files
            for name in before.files:
                np.testing.assert_array_equal(before[name], after[name])
    weights = mix.checked()
    anchor = cases(ANCHOR, 'query_free_wrist_alignment', weights['native']['receipt']['sha256'])
    donor = cases(DONOR, 'change_weighted_wrist', weights['donor']['receipt']['sha256'])
    assert set(anchor) == set(donor)
    router = gate.Gate()
    results = []
    for case, a in anchor.items():
        b = donor[case]
        assert all(a[k] == b[k] for k in KEYS), case
        image, command, state, source = observe(a)
        alt_image, alt_command, alt_state, alt_source = observe(b)
        assert command == alt_command and state == alt_state and source == alt_source
        np.testing.assert_array_equal(image, alt_image)
        triggered, score = router.decide(image, command)
        threshold = router.rules.get(command)
        assert threshold is not None
        results.append(dict(case=case, category=a['category'], task=a['task_index'], score=score,
                            threshold=threshold[0], route='v119' if triggered else 'v184',
                            v184_success=bool(a['success']), v119_success=bool(b['success']),
                            archived_routed_success=bool((b if triggered else a)['success']),
                            identical_first_observation_sha256=source))
    groups = {}
    for name in ('Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise', 'Plus'):
        rows = [r for r in results if r['category'] == name or (name == 'Plus' and r['category'] != 'Clean')]
        groups[name] = dict(cases=len(rows), v184=sum(v['v184_success'] for v in rows),
                            v119=sum(v['v119_success'] for v in rows),
                            routed_archive=sum(v['archived_routed_success'] for v in rows),
                            donor_routes=sum(v['route'] == 'v119' for v in rows),
                            gains=[r['case'] for r in rows if r['archived_routed_success'] and not r['v184_success']],
                            losses=[r['case'] for r in rows if not r['archived_routed_success'] and r['v184_success']])
    assert [group['cases'] for group in groups.values()] == [20, 40, 40, 40, 120]
    result = dict(utc=now(), plan=p['identity_sha256'], receipts={str(f): sha(f) for f in (ANCHOR, DONOR, gate.AUDIT, gate.BANK)},
                  data='historical source-policy traces, first image routing only, no new execution',
                  groups=groups, rows=results, new_rollout_scores=0, optimizer_updates=0)
    target = BASE / 'archived_routing_readback.json'
    assert not target.exists()
    write(target, result)
    print('ARCHIVED_ROUTING_READBACK', groups, flush=True)


if __name__ == '__main__':
    ArgumentParser(description=__doc__).parse_args()
    run()
