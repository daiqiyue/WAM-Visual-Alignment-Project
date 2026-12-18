"""Audits the causal gripper-command switch on completed real rollouts."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v33.common import now, write
from v390_directional_camera_attention import readback
from . import development as phase


def run():
    with TemporaryDirectory() as directory:
        output=Path(directory)/'prefix.json'
        with patch.multiple(readback,BASE=phase.BASE,ARM=phase.ARM):
            readback.run(output)
        data=phase.read(output)
    references={row['case_id']:row for row in phase.read(phase.engine.evaluator.endpoint.ANCHOR)['rows']}
    for row in data['rows']:
        reference=references[row['case']]
        folder=phase.OUT/phase.ARM/'private_rollouts/rollouts'/reference['suite']/row['case']
        trace=[json.loads(x) for x in (folder/'actual_video_noise_seed.jsonl').read_text().splitlines()]
        actions=np.load(folder/'actions.npy',allow_pickle=False)
        state=phase.Phase()
        assert len(trace)==(len(actions)+phase.BLOCK-1)//phase.BLOCK
        for i,entry in enumerate(trace):
            assert entry['chunk']==i and entry['actual_video_seed']==reference['policy_seed']+i
            assert entry['previous_sustained_closed']==state.closed
            if state.closed:
                assert entry['wrist_pixels_changed']==0
            state.advance(actions[i*phase.BLOCK:(i+1)*phase.BLOCK,6]>0)
        row['closed_native_chunks']=sum(x['previous_sustained_closed'] for x in trace)
        row['edited_chunks']=sum(x['wrist_pixels_changed']>0 for x in trace)
        row['actual_seeds_checked']=len(trace)
        if not row['edited_chunks']:
            assert not row['entire_action_array_changed']
    out=phase.BASE/f"verified_phase_prefix_{len(data['rows']):03d}.json"
    if data['rows'] and not out.exists():
        write(out,dict(data,utc=now(),closed_native_chunks=sum(r['closed_native_chunks'] for r in data['rows'])))
    print('PHASE_ATLAS_LIVE_PREFIX',out,len(data['rows']),flush=True)


if __name__=='__main__':
    run()
