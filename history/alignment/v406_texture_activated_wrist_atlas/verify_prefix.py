"""Read and validate every available completed gated-atlas rollout."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from v33.common import now, write
from v390_directional_camera_attention import readback

from . import development as candidate


def verify():
    with TemporaryDirectory() as temp:
        path = Path(temp)/'readback.json'
        with patch.multiple(readback,BASE=candidate.BASE,ARM=candidate.ARM):
            readback.run(path)
        result = candidate.study.read(path)
    archive = {row['case_id']: row for row in candidate.study.read(candidate.engine.evaluator.endpoint.ANCHOR)['rows']}
    for row in result['rows']:
        case = row['case']
        reference = archive[case]
        trial = candidate.OUT/candidate.ARM/'private_rollouts/rollouts'/reference['suite']/case
        trace = trial/'actual_video_noise_seed.jsonl'
        records = [json.loads(line) for line in trace.read_text().splitlines()]
        actions = [json.loads(line) for line in (trial/'action_trace.jsonl').read_text().splitlines()]
        assert len(records)==len(actions)
        assert all(entry['actual_video_seed']==reference['policy_seed']+i and entry['chunk']==i
                   and 0<=entry['wrist_pixels_changed']<=256**2 for i,entry in enumerate(records))
        changed = sum(record['wrist_pixels_changed']>0 for record in records)
        if not changed:
            assert not row['entire_action_array_changed']
        row.update(wrist_changed_chunks=changed,actual_seed_count=len(records))
    result['verified_seeds']=sum(r['actual_seed_count'] for r in result['rows'])
    result['episodes_with_wrist_edits']=sum(r['wrist_changed_chunks']>0 for r in result['rows'])
    count=result['actual_completed']
    assert count>0
    out=candidate.BASE/f'verified_actual_prefix_{count:03d}.json'
    if not out.exists():
        write(out,dict(result,utc=now()))
    print('GATED_ATLAS_ACTUAL_PREFIX',out,'seeds',result['verified_seeds'],
          'episodes with edits',result['episodes_with_wrist_edits'],flush=True)


if __name__=='__main__':
    verify()
