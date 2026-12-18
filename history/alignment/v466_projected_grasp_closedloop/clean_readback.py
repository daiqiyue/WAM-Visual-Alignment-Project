"""Verify that spatial readout changes actually reach the clean simulator actions."""

import json
from pathlib import Path

import numpy as np

from v33.common import sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v426_periodic_context_guard.screen import array_hash

from . import evaluate as e


def measure():
    p = e.checked()
    arm = 'task_region'
    folder = e.OUT / arm
    verification = folder / 'verified_shard0.json'
    audit = e.read(verification)
    slurm_done(audit['job'])
    assert audit['eval_plan_sha256'] == e.read(folder / 'plan.json')['identity_sha256']
    assert [r['case_id'] for r in audit['rows']] == p['cases'][:20]
    baseline = e.baseline.anchor()
    cue = e.probe.cue.CleanExternalCue()
    rows, sources = [], {str(verification):sha(verification)}
    for row in audit['rows']:
        ref = baseline[row['case_id']]
        assert all(row[k] == ref[k] for k in ('task_index', 'policy_seed', 'init_state_id', 'checkpoint_sha256', 'protocol_sha256'))
        candidate, native = (Path(r['metadata']).parent for r in (row, ref))
        directories = ((candidate, row), (native, ref))
        commands, starts = [], []
        for directory, record in directories:
            action_file, guard_file = directory / 'actions.npy', directory / 'canonical_start_guard.json'
            assert sha(action_file) == record['executed_action_array_sha256']
            metadata = e.read(guard_file)
            assert metadata['passed']
            starts.append(metadata['actual'])
            commands.append(np.load(action_file, allow_pickle=False))
            sources.update({str(guard_file):sha(guard_file), str(action_file):sha(action_file)})
        assert starts[0] == starts[1] and min(map(len, commands)) >= 8
        trace_path = candidate / 'projected_trace.jsonl'
        trace = [json.loads(x) for x in trace_path.read_text().splitlines()]
        sources[str(trace_path)] = sha(trace_path)
        assert len(trace) == (len(commands[0]) + 7) // 8
        cells = np.count_nonzero(cue.weights(starts[0]['instruction']))
        for i, block in enumerate(trace):
            assert (block['chunk'], block['seed'], block['cells']) == (i, row['policy_seed'] + i, cells)
            plan = np.asarray(block['sent'], dtype=commands[0].dtype)
            assert array_hash(plan) == block['action_sha256']
            sent = commands[0][8*i:8*(i+1)].copy()
            sent[:, 6] = sent[:, 6] < 0
            np.testing.assert_array_equal(sent, plan[:len(sent)])
        first = commands[0][:8] - commands[1][:8]
        rows.append(dict(case=row['case_id'], task=row['task_index'], cells=int(cells), candidate=bool(row['success']),
                         native=bool(ref['success']), any_action_changed=not np.array_equal(*commands),
                         first_chunk_changed=bool(first.any()), first_translation_rms=float(np.sqrt(np.mean(first[:, :3]**2))),
                         first_rotation_rms=float(np.sqrt(np.mean(first[:, 3:6]**2))),
                         first_gripper_differences=int(np.count_nonzero(first[:, 6])), steps=[len(x) for x in commands],
                         real_command_blocks=len(trace)))
    summary = dict(cases=len(rows), candidate=sum(r['candidate'] for r in rows), native=sum(r['native'] for r in rows),
                   first_block_changes=sum(r['first_chunk_changed'] for r in rows),
                   any_action_changes=sum(r['any_action_changed'] for r in rows),
                   first_translation_rms_median=float(np.median([r['first_translation_rms'] for r in rows])),
                   first_rotation_rms_median=float(np.median([r['first_rotation_rms'] for r in rows])),
                   first_gripper_differences=sum(r['first_gripper_differences'] for r in rows),
                   model_blocks_verified=sum(r['real_command_blocks'] for r in rows))
    result = e.ROOT / 'task_region_clean_readback.json'
    assert not result.exists()
    write(result, dict(plan=p['identity_sha256'], sources=sources, rows=rows, summary=summary))
    print('TASK_REGION_CLEAN_COMMANDS_VERIFIED', summary, flush=True)


if __name__ == '__main__':
    measure()
