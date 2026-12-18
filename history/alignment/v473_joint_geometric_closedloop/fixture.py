"""Check the deployed joint hook, scope, and unchanged action-noise path on CPU."""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from v33.common import sha, write

from . import evaluate as e


def run():
    p = e.checked()
    policy = e.previous.baseline.anchor()
    protocol = e.RUNNER.reference.checked()[1]
    assert protocol['identity_sha256'] == p['protocol']
    assert [c['case_id'] for c in protocol['cases']] == p['cases']
    for shard in e.SHARDS:
        cases = e.background.select(protocol,shard,p['cohorts'])
        assert all(c['suite'] == ('plus' if shard else 'clean') for c in cases)
    source = Path(policy[p['cohorts']['0'][0]]['metadata']).with_name('first_current_before_guard.npz')
    with np.load(source,allow_pickle=False) as frame:
        observation = SimpleNamespace(instruction=str(frame['instruction'].item()),proprio=frame['proprio'])
    field = e.dual.TwoViewCue()
    sampled, active = [], []
    original = np.zeros((8,7),dtype=np.float32)
    runtime = object()

    @contextmanager
    def applied(model,*tensors):
        assert model is runtime and len(tensors)==2 and all(t.shape==(196,) for t in tensors)
        values = [t.numpy().reshape(14,14).copy() for t in tensors]
        active.append(values)
        yield [[0]*32 if x.any() else [] for x in values]

    def predictor(observed,key):
        assert observed is observation
        sampled.append(key)
        return original

    before = torch.random.get_rng_state()
    with patch.object(e.dual,'apply',applied):
        receipts = []
        for shifted in (False,True):
            output,note = e.action(runtime,field,observation,473,predictor,shifted,'cpu')
            assert output is original and note['proprio'] == observation.proprio.tolist()
            assert note['regions'] == [e.array_hash(t) for t in active[-1]]
            receipts.append(note)
    assert sampled == [473,473] and torch.equal(before,torch.random.get_rng_state())
    assert receipts[0]['view_areas'] == receipts[1]['view_areas'] and all(receipts[0]['view_areas'])
    assert all(np.array_equal(right,np.roll(left,(7,7),axis=(0,1))) for left,right in zip(*active,strict=True))
    if not (e.ROOT/'verified_clean.json').exists():
        try:
            e.qualify(p)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError('missing clean receipt accepted')
    path=e.ROOT/'fixture.json'
    assert not path.exists()
    write(path,dict(plan=p['identity_sha256'],source_sha256=sha(__file__), original_observation_sha256=sha(source),
                    scopes=[len(p['cohorts'][str(x)]) for x in e.SHARDS], reroutes_once=True,
                    rng_unchanged=True, areas=receipts[0]['view_areas'], gpu_used=False, model_forward=False))
    print('JOINT_DIRECT_CPU_INTERFACE_VERIFIED',receipts[0]['view_areas'],flush=True)


if __name__ == '__main__':
    run()
