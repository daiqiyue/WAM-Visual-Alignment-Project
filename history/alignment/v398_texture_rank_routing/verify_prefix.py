"""Independently read completed routes while the fixed evaluation is running."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from v33.common import write
from v326_native_wrist_checkpoint_mix import mix
from v390_directional_camera_attention import readback

from . import archive, development as run


def verify():
    weights = mix.checked()
    anchor = archive.cases(archive.ANCHOR, 'query_free_wrist_alignment', weights['native']['receipt']['sha256'])
    donor = archive.cases(archive.DONOR, 'change_weighted_wrist', weights['donor']['receipt']['sha256'])
    endpoints = {'anchor': (anchor, 'v184'), 'donor': (donor, 'v119')}
    expected = {row['case']: row for row in run.read(run.BASE/'archived_routing_readback.json')['rows']}
    with TemporaryDirectory() as temp:
        path = Path(temp)/'prefix.json'
        with patch.multiple(readback, BASE=run.BASE, ARM=run.ARM):
            readback.run(path)
        result = run.read(path)
    plus = []
    for row in result['rows']:
        case = row['case']
        suite = 'clean' if row['category'] == 'Clean' else 'plus'
        trial = run.OUT/run.ARM/'private_rollouts/rollouts'/suite/case
        route = run.read(trial/'episode_route.json')
        records, checkpoint = endpoints[route['mode']]
        original = records[case]
        assert route['first_observation_only'] and route['score'] == expected[case]['score']
        assert checkpoint == expected[case]['route']
        assert row['actions_sha256'] == original['executed_action_array_sha256']
        assert row['success'] == bool(original['success'])
        seed_log = trial/'actual_video_noise_seed.jsonl'
        observed = [json.loads(line) for line in seed_log.read_text().splitlines()]
        assert observed == [dict(chunk=i, actual_video_seed=original['policy_seed']+i, mode=route['mode'])
                            for i in range(original['action_chunks'])]
        row.update(mode=route['mode'], actual_verified_seeds=len(observed))
        if suite == 'plus':
            plus.append(row)
    result['partial_plus'] = dict(plus=len(plus), candidate=sum(r['success'] for r in plus),
                                  native=sum(r['native_success'] for r in plus),
                                  gains=[r['case'] for r in plus if r['success'] and not r['native_success']],
                                  losses=[r['case'] for r in plus if r['native_success'] and not r['success']],
                                  eligible_seeds=sum(r['actual_verified_seeds'] for r in plus))
    target = run.BASE/f"verified_actual_prefix_{result['actual_completed']:03d}.json"
    if not target.exists():
        write(target, result)
    print('ACTUAL_ROUTED_PREFIX', target, result['partial_plus'], flush=True)


if __name__ == '__main__':
    verify()
