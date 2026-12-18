"""Verify first-frame-only gating and the exact native inactive path on recorded inputs."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from v33.common import sha, write

from . import evaluate as e


def run():
    p=e.checked()
    supports=e.read(e.RECEIPT)
    held={r['case']:r for r in supports['rows']}
    assert all(not held[case]['active'] for case in p['cohorts']['0'])
    assert sum(held[c]['active'] for i in ('1','2') for c in p['cohorts'][i])==19
    native=e.direct.previous.baseline.anchor()
    samples=[p['cohorts']['0'][0],next(c for i in ('1','2') for c in p['cohorts'][i] if held[c]['active'])]
    fixture=object.__new__(e.GatedPolicy)
    fixture.field=SimpleNamespace()
    before=np.random.get_state()
    fixture.first=e.gate.FirstObservationGate()
    used=[]
    expected=np.zeros((8,7),dtype=np.float32)

    def predict(obs,key):
        used.append(key)
        return expected

    def advance(policy,obs,key):
        policy.calls+=1
        return obs,key

    def reset(policy):
        policy.calls=0

    seen=[]
    with (patch.multiple(e.BASE_POLICY,action=advance,reset=reset),
          patch.object(e,'ACTIVE_ACTION',Mock(return_value=(expected,{'active_mock':True}))) as active,
          TemporaryDirectory() as w):
        for case in samples:
            folder=Path(native[case]['metadata']).parent
            raw=folder/'first_current_before_guard.npz'
            with np.load(raw,allow_pickle=False) as z:
                obs=SimpleNamespace(instruction=str(z['instruction'].item()),image=z['image'],wrist_image=z['wrist_image'],proprio=z['proprio'])
            dest=Path(w)/case
            dest.mkdir()
            fixture.dest=dest
            fixture.reset()
            fixture.action(obs,475)
            score=e.read(dest/'joint_gate.json')
            assert score=={k:v for k,v in held[case].items() if k not in ('case','category')}
            with patch.object(fixture.first,'evaluate',side_effect=AssertionError('gate re-read the second frame')):
                fixture.action(SimpleNamespace(instruction=obs.instruction),475)
            output,receipt=e.action(None,fixture.field,obs,475,predict,False,'cpu')
            assert output is expected
            if score['active']:
                assert receipt['active_mock']
            else:
                assert receipt['view_areas']==[0,0]
                assert receipt['regions']==[e.direct.array_hash(e.ZERO)]*2
            seen.append(dict(case=case,active=score['active'],source_sha256=sha(raw)))
        assert used==[475] and active.call_count==1
    after=np.random.get_state()
    assert before[0]==after[0] and np.array_equal(before[1],after[1]) and before[2:]==after[2:]
    result=e.ROOT/'fixture.json'
    assert not result.exists()
    write(result,dict(plan=p['identity_sha256'],source_sha256=sha(__file__),archived_partition=dict(clean_active=0,background_active=19),
                      tested=seen,inactive_uses_only_native=True,rng_unchanged=True, real_model_forward=False))
    print('EDGE_GATED_JOINT_CPU_FIXTURE_VERIFIED',seen,flush=True)


if __name__=='__main__':
    run()
