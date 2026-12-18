"""Check completed local injection actions and both actual video seeds."""

from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import json

from v33.common import now, sha, write
from v390_directional_camera_attention import readback
from . import development as branch


def run():
    with TemporaryDirectory() as temp:
        path=Path(temp)/'seen.json'
        with patch.multiple(readback,BASE=branch.BASE,ARM=branch.ARM):
            readback.run(path)
        result=branch.read(path)
    old={r['case_id']:r for r in branch.read(branch.engine.evaluator.endpoint.ANCHOR)['rows']}
    full_rgb=branch.BASE.parent/'v406_texture_activated_wrist_atlas/verified_direct.json'
    earlier={r['case']:r for r in branch.read(full_rgb)['rows']}
    for row in result['rows']:
        case=row['case']
        native=old[case]
        folder=branch.OUT/branch.ARM/'private_rollouts/rollouts'/native['suite']/case
        actual=[json.loads(raw) for raw in (folder/'actual_video_noise_seed.jsonl').read_text().splitlines()]
        chunks=[json.loads(raw) for raw in (folder/'action_trace.jsonl').read_text().splitlines()]
        assert len(actual)==len(chunks)
        for i,(rec,cmd) in enumerate(zip(actual,chunks,strict=True)):
            seed=native['policy_seed']+i
            assert rec['chunk']==i and rec['actual_video_seed']==seed==cmd['video_seed']
            assert rec['video_conditioning_seeds']==[seed]*(2 if rec['wrist_pixels_changed'] else 1)
        edited=sum(a['wrist_pixels_changed']>0 for a in actual)
        if not edited:
            assert not row['entire_action_array_changed']
        row.update(edited_chunks=edited,planning_chunks=len(actual),video_encodings=len(actual)+edited,
                   full_rgb_success=earlier[case]['success'])
    plus=[r for r in result['rows'] if r['category']!='Clean']
    summary=dict(cases=len(plus),local_successes=sum(r['success'] for r in plus),
         native_successes=sum(r['native_success'] for r in plus),full_rgb_successes=sum(r['full_rgb_success'] for r in plus),
         episodes_edited=sum(r['edited_chunks']>0 for r in plus),
         edited_chunks=sum(r['edited_chunks'] for r in plus),planning_chunks=sum(r['planning_chunks'] for r in plus))
    target=branch.BASE/f"verified_dual_seed_prefix_{len(result['rows']):03d}.json"
    if not target.exists():
        write(target,dict(result,utc=now(),same_case_plus=summary,full_rgb_receipt_sha256=sha(full_rgb)))
    print('LOCAL_WRIST_COMPLETE_PREFIX',target,summary,flush=True)


if __name__=='__main__':
    run()
