"""Recover the validated wait trajectory saved before a JSON receipt error."""

from pathlib import Path
import json

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.placement_pose_retrieval.live import LOCK, OUTPUT, WAIT, performed_release


key = 'camera_followup_clean_t00_i13'
source = OUTPUT / 'GPU_7588846' / key / 'wait/retrieval'
plan = read(LOCK)
old = Path(plan['refs'][key]['retrieval'])
reference = read(old)
metadata = read(source / 'metadata.json')
first = read(source / 'canonical_start_guard.json')
assert (source / 'verified.json').stat().st_size == 0
assert first['actual'] == first['expected'] == reference['first'] and first['passed']
assert metadata['case_id'] == key and metadata['status'] == 'completed' and metadata['reset_and_all_chunk_seeds_verified']
assert type(metadata['success']) is bool
actions = np.load(source / 'actions.npy', allow_pickle=False)
baseline = np.load(old.with_name('actions.npy'), allow_pickle=False)
assert len(actions) == metadata['steps'] and len(baseline) == reference['steps']
initial = source / 'initial_sim_state.npy'
assert sha(initial) == reference['assets']['initial_sim_state.npy']
hold = np.flatnonzero(np.all(actions[:, :6] == 0, axis=1) & (actions[:, 6] == 1))
starts = [int(block[0]) for block in np.split(hold, np.flatnonzero(np.diff(hold) != 1) + 1) if len(block) == WAIT]
assert len(starts) == 2 and len(actions) == len(baseline) + len(starts) * WAIT
assert len(hold) == len(starts) * WAIT
np.testing.assert_array_equal(actions[:starts[0]], baseline[:starts[0]])
events = []
for opened, step in enumerate(starts):
    original_index = step - opened * WAIT
    assert baseline[original_index, 6] == -1 and baseline[original_index - 1, 6] == 1
    item = performed_release(dict(physical=step, source=original_index, recovered_from_executed_commands=True), actions)
    assert item['did_open']
    events.append(item)
trace = [json.loads(line) for line in (source / 'action_trace.jsonl').read_text().splitlines()]
assert len(trace) == (len(actions) + 7) // 8 and trace[0]['action_sha256'] == reference['first_packet']
assert all(row['chunk'] == index and row['counter_before'] == index and row['video_seed'] == 7 + index
           and row['action_seed'] == 8 + index and row['all_finite'] and row['shape'] == [8, 7]
           for index, row in enumerate(trace))
assets = ('metadata.json', 'reset.json', 'actions.npy', 'initial_sim_state.npy', 'first_actor_input.json',
          'raw_initial_state_guard.json', 'canonical_start_guard.json', 'action_trace.jsonl')
out = OUTPUT / 'GPU_7588846_recovered' / key / 'wait/retrieval'
out.mkdir(parents=True)
for filename in assets:
    (out / filename).symlink_to(source / filename)
(out.parents[1] / 'qualified_start.json').symlink_to(source.parents[1] / 'qualified_start.json')
write(out / 'verified.json', dict(execution=sha(LOCK), case=key, arm='retrieval', variant='wait', job='7588846',
      first=first['actual'], choice='retrieval', donor=None, steps=metadata['steps'], success=metadata['success'],
      reason=metadata['termination_reason'], placement=events,
      assets={name: sha(out / name) for name in assets}, first_packet=trace[0]['action_sha256'],
      recovered_receipt_from=str(source), recovery_scope='Completed execution and release timing reconstructed. Donor ID unavailable.'))
print('Recovered completed score and both actual release timings without another trial.', events)
