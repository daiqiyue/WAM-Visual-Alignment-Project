"""CPU artifact audit; uses real metadata, reset, actions and initial inputs."""
import csv
import json
from pathlib import Path
import numpy as np
from .common import PARENT, ROOT, read, sha, digest


def audit_case(plan, model, out, case):
    dest = Path(out) / case['suite'] / case['case_id']
    meta = read(dest / 'metadata.json')
    expected = digest(dict(plan=plan['identity_sha256'], model=model, sources=plan['sources']))
    assert meta['status'] == 'completed' and meta['v6_contract'] == expected
    assert isinstance(meta['success'], bool) and meta['checkpoint_sha256'] == model['sha256']
    assert meta['case_id'] == case['case_id'] and meta['task_index'] == case['task_index']
    assert meta['reset_and_all_chunk_seeds_verified'] and not meta.get('exceptions', [])
    if meta['success']:
        assert meta['termination_reason'] == 'simulator_success'
    else:
        assert meta['termination_reason'] == '520_step_limit' and meta['steps'] == 520
    reset = read(dest / 'reset.json'); seed = case['spec']['policy_seed']
    assert reset['counter'] == 0 and reset['reference_cache_entries_after'] == 0 and reset['RNG_seed'] == seed
    trace = [json.loads(line) for line in (dest / 'action_trace.jsonl').read_text().splitlines()]
    assert len(trace) == (meta['steps'] + 7) // 8
    assert all(t['chunk'] == i and t['counter_before'] == i and t['video_seed'] == seed + i
               and t['action_seed'] == seed + i + 1 and t['all_finite'] for i, t in enumerate(trace))
    actions = np.load(dest / 'actions.npy'); state = np.load(dest / 'initial_sim_state.npy')
    assert actions.shape == (meta['steps'], 7) and np.isfinite(actions).all() and np.isfinite(state).all()
    video = dest / 'simulator_rollout.mp4'; assert video.is_file() and video.stat().st_size > 0
    row = dict(case_id=case['case_id'], task_index=case['task_index'], suite=case['suite'], category=case['category'],
               base_task_name=case['spec']['base_task_name'], Plus_id=case['spec'].get('id'), Plus_name=case['spec'].get('name'),
               status='completed', success=meta['success'], steps=meta['steps'], termination_reason=meta['termination_reason'],
               checkpoint_sha256=model['sha256'], plan_sha256=plan['identity_sha256'],
               metadata=str(dest / 'metadata.json'), video=str(video.resolve()), reset_cache_RNG_actions_verified=True)
    return row, dict(state=state, inputs=read(dest / 'first_input.json'), actions=actions, success=meta['success'])


def paired(control, method, case, label):
    assert np.array_equal(control['state'], method['state']), ('Physical start mismatch', case['case_id'])
    assert control['inputs'] == method['inputs'], ('Initial inputs mismatch', case['case_id'])
    n = min(8, len(control['actions']), len(method['actions']))
    delta = method['actions'][:n] - control['actions'][:n]
    a, b = control['success'], method['success']
    return dict(control=label, case_id=case['case_id'], task_index=case['task_index'], suite=case['suite'], category=case['category'],
                control_success=a, method_success=b, initial_physics_exact=True, initial_input_exact=True,
                comparison='gain' if b and not a else 'loss' if a and not b else 'both_success' if a else 'both_failure',
                first_chunk_translation_command_RMS=float(np.sqrt(np.mean(delta[:, :3] ** 2))),
                first_chunk_rotation_command_RMS=float(np.sqrt(np.mean(delta[:, 3:6] ** 2))),
                first_chunk_gripper_disagreements=int(np.count_nonzero(delta[:, 6])))


def references():
    plan = read(PARENT / 'evidence/control1000_plan.json')
    proof = read(PARENT / 'evidence/closedloop_summary.json')
    assert proof['valid_new_trials'] == 60 and proof['paired_starts_verified'] == 30
    for name, expected in proof['metadata_sha256'].items(): assert sha(ROOT / name) == expected
    rows, observed = [], {}
    for model in plan['models']:
        mode = model['mode']; out = PARENT / 'outputs/matched1000_attempt0' / mode / 'seed0'
        status = read(out / 'status.json'); assert status['status'] == 'completed' and len(status['results']) == 30
        restore = read(out / 'checkpoint_restore_exact.json'); assert restore['passed'] and restore['tensors'] == 336
        for case in plan['cases']:
            row, value = audit_case(plan, model, out, case)
            row.update(model=mode, source='reused fixed1000 reference, not a new rollout')
            rows.append(row); observed[mode, case['case_id']] = value
    assert len(rows) == 60
    return plan, rows, observed


def write_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
