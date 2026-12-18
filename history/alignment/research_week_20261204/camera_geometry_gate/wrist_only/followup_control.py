"""Execute the clean-qualified wrist policy on the independent camera panel."""

from argparse import ArgumentParser
import fcntl
import json
from pathlib import Path

import numpy as np
import torch

from .. import camera_closedloop as camera, followup_panel
from ..qualify import read, sha, write
from . import clean_control, distillation
from .wide_retrieval import WideWristPolicy


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'wrist_followup_control_lock.json'
RUNS = HERE / 'wrist_followup_control_runs'
ARMS = ('native', 'joint', *clean_control.ARMS)


def qualified_cases(reset_receipt):
    completed = read(reset_receipt)
    assert completed['passed'] and completed['plan'] == sha(followup_panel.PLAN)
    assert completed['scored_rollouts'] == completed['training_inputs'] == 0
    journal = reset_receipt.with_name('resets.jsonl')
    assert completed['raw'] == sha(journal)
    plan = read(followup_panel.PLAN)
    distillation.verify_manifest(plan)
    cases, witnesses = {}, {}
    expected = plan['clean'] + plan['camera']
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    assert len(rows) == len(expected) == 60
    for row, candidate in zip(rows, expected, strict=True):
        case, first = row['case_spec'], row['first']
        assert row['case'] == candidate['case_id'] and all(case[key] == value for key, value in candidate.items())
        assert all(row[key] for key in ('repeated_exact', 'matched_physics', 'wrist_rgb_unchanged', 'changed_only_expected_view'))
        assert row['camera_settings_changed'] == (case['category'] == 'Camera Viewpoints') and not first['goal_before_policy']
        cases[row['case']] = dict(case, CPU_warm_physics_sha256=first['post_warmup_simulator_state_sha256'])
        witnesses[row['case']] = first
    assert len(cases) == 60
    return cases, witnesses


def freeze(reset_receipt):
    clean = HERE / 'wrist_clean_control_results.json'
    verification = read(clean)
    assert verification['passed_clean_control'] and verification['new_rollouts'] == 40 and verification['plus_rollouts'] == 0
    assert verification['lock'] == sha(clean_control.LOCK)
    cases, _ = qualified_cases(reset_receipt)
    smoke = [next(key for key, case in cases.items() if case['task_index'] == 0 and case['category'] == category)
             for category in ('Clean', 'Camera Viewpoints')]
    groups = [[key for key, case in cases.items() if case['task_index'] // 2 == slot and key not in smoke]
              for slot in range(5)]
    sources = (Path(__file__), HERE / 'followup_control_protocol.md', HERE / 'FOLLOWUP_CONTROL.sbatch',
               clean, clean_control.LOCK, reset_receipt, reset_receipt.with_name('resets.jsonl'), followup_panel.PLAN)
    write(LOCK, dict(sources={str(path): sha(path) for path in sources}, reset=str(reset_receipt), arms=list(ARMS),
                     shards=[smoke, *groups], seed=7, step_limit=520, policy_updates=0, planned_rollouts=240))


def inputs():
    lock = read(LOCK)
    distillation.verify_manifest(lock)
    clean, _, baseline, _, _, plan, _, coefficients, projections = clean_control.inputs()
    assert lock['seed'] == clean['seed'] and lock['step_limit'] == clean['step_limit'] and lock['arms'] == list(ARMS)
    cases, witnesses = qualified_cases(Path(lock['reset']))
    assert len(cases) == sum(map(len, lock['shards'])) == len({key for shard in lock['shards'] for key in shard})
    assert set(cases) == {key for shard in lock['shards'] for key in shard}
    return lock, sha(LOCK), clean['method'], baseline, plan, cases, witnesses, coefficients, projections


def check(path, case, identity, actor, start):
    if actor == 'native':
        row = camera.runner.checked_arm(path, case, identity)
        assert row['variant'] == actor and row['first'] == start
        return dict(success=int(row['success']), steps=row['steps'], native_steps=row['steps'], receipt=str(path),
                    receipt_sha256=sha(path), first_packet=row['first_packet'])
    summary = clean_control.checked_result(path, case, identity, actor, dict(first=start))
    return dict(summary, first_packet=read(path)['first_packet'])


def complete_arms(key, case, identity, start):
    accepted = {}
    for actor in ARMS:
        role = 'native' if actor == 'native' else 'retrieval'
        matches = list(RUNS.glob(f'GPU_*/{key}/{actor}/{role}/verified.json'))
        if matches:
            path, = matches
            accepted[actor] = check(path, case, identity, actor, start)
    assert not accepted or 'native' in accepted
    return accepted


def trial(policy, pipe, process, case, canonical, key, actor, out, identity, job):
    role = 'native' if actor == 'native' else 'retrieval'
    dest = out / key / actor / role
    dest.mkdir(parents=True)
    policy.dest, policy.arm_under_test = dest, role
    result = camera.runner.old.run_trial(policy, process, pipe, dict(case=case, first=canonical), dest)
    record = dict(execution=identity, case=key, arm=role, variant=actor, job=job, first=canonical,
                  first_packet=camera.runner.packet_trace(dest / 'action_trace.jsonl', result['steps']),
                  choice=policy.choice, success=result['success'], steps=result['steps'], reason=result['termination_reason'],
                  assets={name: sha(dest / name) for name in camera.runner.ARTIFACTS})
    if role == 'retrieval':
        trace = dest / 'controller_trace.json'
        write(trace, policy.trace)
        record['controller_trace'] = sha(trace)
    receipt = dest / 'verified.json'
    write(receipt, record)
    checked = check(receipt, case, identity, actor, canonical)
    print('verified follow-up policy', key, actor, flush=True)
    return checked


@torch.no_grad()
def run(slot):
    lock, identity, method, baseline, plan, cases, witnesses, coefficients, projections = inputs()
    allocation = camera.runner.old.live_allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    out = RUNS / f"GPU_{allocation['JobId']}"
    out.mkdir(parents=True)
    count = 0
    with (RUNS / f'shard_{slot}.lock').open('a') as guard, camera.policy_for(plan, baseline['threshold']) as base:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        joint = base.coeff
        candidate = base if projections is None else WideWristPolicy(base, method['width'], coefficients['candidate_wrist'], projections)
        with camera.runner.renderer(out / 'renderer', base.ext.rt.mode) as (process, pipe):
            for key in lock['shards'][slot]:
                case, witness = cases[key], witnesses[key]
                rows = complete_arms(key, case, identity, witness)
                if set(rows) == set(ARMS):
                    continue
                pipe.send(('qualify', case, witness))
                assert pipe.poll(180), 'Timed out qualifying the two live resets'
                status, evidence = pipe.recv()
                assert status == 'qualified', evidence
                canonical = evidence['first']
                assert canonical == evidence['second'] == witness, 'Live reset differs from the fixed follow-up witness'
                base_dir = out / key
                base_dir.mkdir()
                write(base_dir / 'qualified_start.json', evidence)
                routes = ARMS if case['task_index'] % 2 == 0 else ('native', *reversed(ARMS[1:]))
                for actor in routes:
                    if actor in rows:
                        continue
                    policy = candidate if actor == 'candidate_wrist' else base
                    policy.case = case
                    policy.first_native = rows['native']['first_packet'] if rows else None
                    policy.expected_start = dict(observation={name: canonical[name] for name in camera.runner.OBSERVATION},
                                                 physics=case['CPU_warm_physics_sha256'], raw=case['raw_float64_sha256'])
                    policy.coeff = coefficients.get(actor, joint)
                    rows[actor] = trial(policy, pipe, process, case, canonical, key, actor, out, identity, allocation['JobId'])
                    count += 1
    write(out / 'completed.json', dict(execution=identity, slot=slot, cases=lock['shards'][slot], new_rollouts=count))


def paired_transfer(rows, cases):
    clean = {(row['task'], cases[row['case']]['init_state_id']): row for row in rows if row['category'] == 'Clean'}
    assert len(clean) == 20
    comparisons = []
    for view in rows:
        if view['category'] != 'Camera Viewpoints':
            continue
        anchor = clean[view['task'], cases[view['case']]['init_state_id']]
        paired = {}
        for arm in ARMS:
            first, second = anchor['arms'][arm], view['arms'][arm]
            clean_actions = np.load(Path(first['receipt']).with_name('actions.npy'), allow_pickle=False)
            camera_actions = np.load(Path(second['receipt']).with_name('actions.npy'), allow_pickle=False)
            length = min(len(clean_actions), len(camera_actions))
            differences = np.flatnonzero(np.any(clean_actions[:length] != camera_actions[:length], axis=1))
            prefix = int(differences[0]) if len(differences) else length
            paired[arm] = dict(first_packet_same=first['first_packet'] == second['first_packet'],
                               equal_action_prefix_steps=prefix, clean_success=first['success'],
                               camera_success=second['success'],
                               complete_action_sequence_same=(prefix == len(clean_actions) == len(camera_actions)))
        comparisons.append(dict(clean=anchor['case'], camera=view['case'], arms=paired))
    assert len(comparisons) == 40
    summary = {}
    for arm in ARMS:
        outcomes = [pair['arms'][arm] for pair in comparisons]
        summary[arm] = dict(first_packet_same=sum(row['first_packet_same'] for row in outcomes),
                            median_equal_action_prefix_steps=float(np.median([row['equal_action_prefix_steps'] for row in outcomes])),
                            complete_action_sequence_same=sum(row['complete_action_sequence_same'] for row in outcomes),
                            clean_success_pairs=sum(row['clean_success'] for row in outcomes),
                            camera_success_after_clean_success=sum(row['clean_success'] and row['camera_success'] for row in outcomes))
    return dict(pairs=comparisons, summary=summary)


def report():
    lock, identity, method, _, _, cases, witnesses, _, _ = inputs()
    rows = []
    for key, case in cases.items():
        arms = complete_arms(key, case, identity, witnesses[key])
        assert set(arms) == set(ARMS)
        rows.append(dict(case=key, task=case['task_index'], category=case['category'], arms=arms))
    groups = {}
    for category in ('Clean', 'Camera Viewpoints'):
        subset = [row for row in rows if row['category'] == category]
        numeric = [dict(task=row['task'], success=row['arms']['candidate_wrist']['success'],
                        **{arm: row['arms'][arm]['success'] for arm in ARMS}) for row in subset]
        groups[category] = dict(trials=len(subset), successes={arm: sum(row[arm] for row in numeric) for arm in ARMS},
                                comparisons={arm: camera.compare(numeric, arm) for arm in ARMS[:-1]},
                                continuation={arm: sum(row['arms'][arm]['native_steps'] for row in subset) /
                                                   sum(row['arms'][arm]['steps'] for row in subset) for arm in ARMS})
    assert sum(group['trials'] for group in groups.values()) * len(ARMS) == lock['planned_rollouts'] == 240
    write(HERE / 'wrist_followup_control_results.json', dict(lock=identity, method=method, groups=groups, rows=rows,
          matched_camera_transfer=paired_transfer(rows, cases), scored_rollouts=240, plus_training_inputs=0))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'report'))
    parser.add_argument('argument', nargs='?')
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze(Path(args.argument).resolve())
    elif args.mode == 'run':
        run(int(args.argument))
    else:
        report()
