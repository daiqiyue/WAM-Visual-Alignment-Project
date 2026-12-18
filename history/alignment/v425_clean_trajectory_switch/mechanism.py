"""Check sent actions and summarize intervention timing in the completed cohort."""

import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

from . import gate


def run():
    full_path = gate.HERE / 'verified_140.json'
    summary = gate.read(full_path)
    assert summary['trials'] == 140
    native_dir = gate.HERE.parent / 'v184_query_free_wrist_policy' / 'development'
    native = {r['case_id']: r for i in range(7) for r in gate.read(native_dir / f'verified_shard{i}.json')['rows']}
    count, switched = 0, []
    for item in summary['rows']:
        case = item['case']
        path = Path(item['metadata']).parent
        baseline = Path(native[case]['metadata']).parent
        data = np.load(path / 'actions.npy', allow_pickle=False)
        trace = [json.loads(line) for line in (path / 'action_trace.jsonl').read_text().splitlines()]
        assert len(trace) == (len(data) + 7) // 8
        for i, record in enumerate(trace):
            block = data[8 * i:8 * (i + 1)].copy()
            assert record['chunk'] == i and record['video_seed'] == 7 + i and record['action_seed'] == 8 + i
            if len(block) == 8:
                block[:, 6] = block[:, 6] < 0
                assert hashlib.sha256(block.tobytes()).hexdigest() == record['action_sha256'], case
                count += 1
        step = item['switch_step']
        if step is not None:
            anchor = np.load(baseline / 'actions.npy', allow_pickle=False)
            limit = min(len(data), len(anchor), step + 8)
            assert limit > step
            changed = np.any(data[step:limit] != anchor[step:limit], axis=1)
            first = next((step + i for i, value in enumerate(changed) if value), None)
            switched.append(dict(case=case, category=item['category'], step=step, potential_steps_remaining=520-step,
                                 native=item['native'], success=item['success'], first_changed_command=first))
    assert len(switched) == summary['switches']
    groups = {}
    for name in ('Clean', 'Plus', 'Light Conditions', 'Background Textures', 'Sensor Noise'):
        items = [r for r in summary['rows'] if r['category'] == name or (name == 'Plus' and r['category'] != 'Clean')]
        switches = [r['switch_step'] for r in items if r['switch_step'] is not None]
        groups[name] = dict(cases=len(items), switched=len(switches), median_switch_step=median(switches) if switches else None,
                            early_switches=sum(s <= 64 for s in switches),
                            baseline_failures=sum(not r['native'] for r in items),
                            baseline_failures_switched=sum(not r['native'] and r['switch_step'] is not None for r in items),
                            gains=sum(r['success'] and not r['native'] for r in items),
                            losses=sum(r['native'] and not r['success'] for r in items))
    gate.write_new(gate.HERE / 'mechanism.json', dict(source_sha256=gate.sha(full_path),
                   verified_full_action_blocks=count, groups=groups, switches=switched))
    print('ROUTER_ACTIONS_AND_TIMING_VERIFIED', count, groups, flush=True)


if __name__ == '__main__':
    run()
