"""Prelock the matched policies' clean and visual-OOD development cases."""
from collections import Counter
import json
from pathlib import Path

from v33.common import digest, sha, write
from v112_fresh_head_evaluation.common import BASE as REFERENCE, checked_plan

BASE = Path(__file__).resolve().parent
MANIFEST = BASE / 'evaluation_manifest.json'
ARMS = ('control', 'grouped_patch')
FAMILY = 'v113_matched_grouped_H17_final5000'


def build():
    execution, protocol = checked_plan()
    cases = protocol['cases']
    counts = Counter(case['category'] for case in cases)
    assert counts == {'Clean': 20, 'Light Conditions': 40, 'Background Textures': 40, 'Sensor Noise': 40}
    assert len({case['case_id'] for case in cases}) == 140
    assert all(case['suite'] == 'clean' for case in cases[:20])
    assert all(case['suite'] != 'clean' for case in cases[20:])
    assert Counter(case['task_index'] for case in cases[:20]) == {i: 2 for i in range(10)}
    assert Counter(case['task_index'] for case in cases[20:]) == {i: 12 for i in range(10)}
    result = dict(
        family=FAMILY, role='matched exposed development evaluation',
        scope=protocol['scope'], model_arms=list(ARMS), checkpoint_step=5000,
        checkpoint_selection='Fixed final5000 per arm, locked before training and evaluation.',
        policy_input='Current external/wrist RGB, proprioception, and instruction; Cosmos future-noise slots.',
        policy_seed=7, step_limit=520, replan_steps=8, no_redo_step_limit_failures=True,
        complete_case_pairing=True, clean_per_arm=20, ood_per_arm=120, unique_policy_case_pairs=280,
        counts_per_arm=dict(counts), ordered_case_ids=[case['case_id'] for case in cases],
        reference_execution_sha256=execution['identity_sha256'], reference_protocol_sha256=protocol['identity_sha256'],
        reference_protocol_file_sha256=sha(REFERENCE / 'evaluation_protocol.json'),
    )
    result['identity_sha256'] = digest(result)
    return result, protocol


def checked_evaluation():
    result, protocol = build()
    assert json.loads(MANIFEST.read_text()) == result
    return result, protocol


if __name__ == '__main__':
    result, _ = build()
    if MANIFEST.exists():
        checked_evaluation()
    else:
        write(MANIFEST, result)
    print(json.dumps({key: result[key] for key in ('counts_per_arm', 'unique_policy_case_pairs', 'identity_sha256')}))
