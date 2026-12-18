"""Exercise the real scoring adapter without simulation or new model inference."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v33.common import sha, write

from . import probe


def run():
    plan = probe.checked()
    identity = probe.read(probe.IDENTITY)['benchmark_to_training']
    old = probe.read(probe.prior.slots.parent.OLD_ACTIONS)['rows']
    previous = probe.read(probe.prior.PLAN)
    catalogue = probe.read(probe.prior.slots.PLAN)
    assert catalogue['identity_sha256'] == previous['reference'] == plan['reference']
    bank = {i:object() for i in range(10)}
    headers, fixtures, actual = {}, {}, {}

    def matched(_rt, observation, seed, selected, _positions, _encode):
        key = int(observation.image.item())
        expected = fixtures[key]
        assert observation.wrist_image.item() == 255-key
        assert observation.proprio.item() == key
        assert selected is bank[expected['reference_task']] and selected is not bank[expected['benchmark_task']]
        assert seed == expected['legacy']['seed']
        return {'native':expected['legacy']['blocks']['ood']}, {}

    with TemporaryDirectory() as folder:
        path = Path(folder)
        for case, expected in plan['expected_cases'].items():
            anchor = catalogue['pairs'][case]
            instruction = identity[str(expected['benchmark_task'])]['instruction']
            for name in (case,anchor):
                headers[name] = dict(actual=dict(instruction=instruction))
            packet = {}
            for lead in plan['leads']:
                key = len(fixtures)
                fixtures[key] = dict(**expected,legacy=old[f'{case}:{lead}'])
                packet[f'{lead}_image'] = np.array([key],dtype=np.uint8)
                packet[f'{lead}_wrist'] = np.array([255-key],dtype=np.uint8)
                packet[f'{lead}_pose'] = np.array([key],dtype=np.float32)
            np.savez(path/f'{case}.npz',**packet)
            if not (path/f'{anchor}.npz').exists():
                np.savez(path/f'{anchor}.npz')
        with (patch.object(probe.prior.slots.regional,'check_pair') as attest,
              patch.object(probe.prior,'actions',side_effect=matched)):
            for part in ('0','1'):
                actual.update(probe.score_plus(part,path,path,plan,catalogue,{'cases':headers},None,None,None,bank,None))
            assert attest.call_count == 80

    assert set(actual)==set(old) and all(r['reference_task']!=r['task'] for r in actual.values())
    fixture = Path(__file__)
    receipt = fixture.parent/'route_cpu_check.json'
    assert not receipt.exists()
    write(receipt,dict(plan=plan['identity_sha256'],fixture_sha256=sha(fixture),
                       cases=40,states=80,incorrect_indices_detected=80,optimizer_updates=0,new_rollouts=0))
    print('CORRECT_TASK_PATCH_ROUTE_FIXTURE_PASSED',len(actual),flush=True)


if __name__=='__main__':
    run()
