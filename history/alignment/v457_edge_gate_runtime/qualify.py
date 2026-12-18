"""Check the deployment-facing gate against the frozen first-observation readback."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from v456_instruction_matched_edge_gate import probe as reference

from .gate import FirstObservationGate


ROOT = Path(__file__).resolve().parent


def qualify():
    source = reference.ROOT/'completed.json'
    previous = reference.read(source)
    plan = reference.read(reference.PLAN)
    assert previous['plan'] == reference.sha(reference.PLAN)
    assert previous['calibration'] == reference.sha(reference.CAL)
    before = np.random.get_state()
    with patch.object(np, 'load', side_effect=AssertionError('gate initialization read a rollout packet')):
        gate = FirstObservationGate()
    locked = {row['case']:row for row in previous['dev_rows']}
    rows = []
    for sample in plan['starts']:
        path = Path(sample['observation'])
        assert reference.sha(path) == plan['sources'][str(path)]
        with np.load(path, allow_pickle=False) as arrays:
            obs = SimpleNamespace(instruction=str(arrays['instruction'].item()),
                                  image=arrays['image'], wrist_image=arrays['wrist_image'])
        gate.reset()
        decision = gate.evaluate(obs)
        expected = locked[sample['case']]
        assert all(decision[key] == expected[key] for key in ('exterior', 'wrist', 'weakest', 'reference_task'))
        with patch.object(reference, 'score', side_effect=AssertionError('the gate reread a later frame')):
            later = SimpleNamespace(instruction=obs.instruction)
            assert gate.evaluate(later) == decision
        rows.append(dict(case=sample['case'], category=sample['category'], **decision))
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    counts = Counter(r['category'] for r in rows if r['active'])
    assert len(rows) == len(locked) == 140
    assert all(counts[k] == prior['alert'] for k, prior in previous['summary'].items()
               if k != 'independent_clean_demos')
    sources = (Path(__file__), ROOT/'gate.py', reference.PLAN, reference.CAL, source, reference.edge.SPLIT)
    reference.write(ROOT/'verified.json', dict(sources={str(f):reference.sha(f) for f in sources},
                    counts={k:counts[k] for k in ('Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise')},
                    rows=rows, reset_checked=True, rng_unchanged=True, optimizer_updates=0, new_rollouts=0))
    print('FIRST_OBSERVATION_GATE_VERIFIED', counts, flush=True)


if __name__ == '__main__':
    qualify()
