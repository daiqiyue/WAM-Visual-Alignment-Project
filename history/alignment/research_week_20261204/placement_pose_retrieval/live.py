"""Compare source-pose feedback and a timed wait on exposed viewpoint cases."""

from argparse import ArgumentParser
import json
from pathlib import Path
import time

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from . import experiment as offline
from .policy import WAIT, PlacementPoseClock


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'live_lock_v2.json'
OUTPUT = HERE / 'live_runs'
PRIOR = HERE.parent / 'camera_geometry_gate/canonical_view'
ARMS = ('wait', 'source')


def performed_release(event, actions):
    step = int(event['physical']) + WAIT
    return dict(event, commanded_release=step, did_open=bool(step < len(actions) and actions[step, 6] == -1))


def freeze(clean_receipt):
    fixture_actions = np.zeros((WAIT + 1, 7))
    fixture_actions[WAIT, 6] = -1
    assert json.loads(json.dumps(performed_release({'physical': 0}, fixture_actions)))['did_open']
    assert not performed_release({'physical': 1}, fixture_actions)['did_open']
    measured = read(clean_receipt)
    clean_lock = read(offline.LOCK)
    assert measured['lock'] == sha(offline.LOCK) and measured['unique_clean_episodes'] == 70
    assert all(sha(Path(path)) == h for path, h in measured['sources'].items())
    assert clean_lock['equal_wait_steps'] == WAIT and clean_lock['plus_training_inputs'] == measured['plus_inputs'] == 0
    scores = measured['scores']
    assert scores['source'] >= scores['base'] and scores['source'] - scores['wait'] >= 2
    grouped = {(r['task'], r['episode'], r['arm']): r for r in measured['rows']}
    for task, episode, arm in grouped:
        if arm != 'source':
            continue
        current, control = grouped[task, episode, arm], grouped[task, episode, 'wait']
        if current['success'] > control['success']:
            assert all(str(event['source']) in current['released'] for event in current['holds'])
    history = PRIOR / 'independent_control.json'
    previous_lock = PRIOR / 'control_lock.json'
    old = read(history)
    old_plan = read(previous_lock)
    assert old['lock'] == sha(previous_lock) and old['new_scored_rollouts'] == 180
    grouping = old_plan['shards']['fresh']
    assert sorted(key for group in grouping for key in group) == sorted(row['case'] for row in old['rows'])
    refs, files = {}, []
    for row in old['rows']:
        key = row['case']
        refs[key] = {}
        for arm in ('native', 'retrieval'):
            p = Path(row[arm]['receipt'])
            actual = read(p)
            assert actual['execution'] == old['lock'] and (actual['case'], actual['variant']) == (key, arm)
            files.append(p)
            refs[key][arm] = str(p)
    parent = HERE / 'live_lock.json'
    prior_lock = read(parent)
    assert prior_lock['arms'] == list(ARMS) and prior_lock['shards'] == grouping and prior_lock['refs'] == refs
    paths = [Path(__file__), HERE / 'LIVE.sbatch', HERE / 'LIVE_REPORT.sbatch', HERE / 'live_protocol.md', parent,
             offline.LOCK, clean_receipt, previous_lock, history, Path(old_plan['fresh_reset']), *files]
    write(LOCK, dict(sources={str(path): sha(path) for path in paths}, refs=refs, shards=grouping, arms=list(ARMS),
                     reset=old_plan['fresh_reset'], prior_lock=str(previous_lock), checkpoint=old_plan['checkpoint'],
                     seed=7, case_exposure='previously scored development', planned_new_rollouts=120,
                     plus_training_inputs=0, clean_source_gate=dict(base=scores['base'], wait=scores['wait'], source=scores['source'])))
    print('locked direct development wait/source protocol', sha(LOCK), flush=True)


def get_cases():
    from research_week_20261204.camera_geometry_gate.wrist_only.followup_control import qualified_cases

    lock = read(LOCK)
    assert all(sha(Path(path)) == digest for path, digest in lock['sources'].items())
    clean = read(offline.LOCK)
    assert all(sha(Path(path)) == digest for path, digest in clean['sources'].items())
    cases, witnesses = qualified_cases(Path(lock['reset']))
    assert set(cases) == set(lock['refs'])
    return lock, cases, witnesses


def policy_from(base):
    import torch
    from research_week_20261204.clean_appearance_router.expanded_transport import TransportPolicy
    from research_week_20261204.scene_retrieval_alignment import direct as direct_policy

    class LivePlacement(TransportPolicy):
        def reset(self):
            self.placement = None
            return super().reset()

        def action(self, current, seed):
            assert seed == 7 and self.arm_under_test == 'retrieval'
            chunk = self.calls
            if chunk == 0:
                value = super().action(current, seed)
                task = self.names[current.instruction]
                windows, bank, roles = self.placement_banks[task]
                self.placement = PlacementPoseClock(self.selected, self.shifts, windows.get(self.selected['e'], {}),
                                                    self.target, roles, bank, self.release_arm)
                np.testing.assert_array_equal(value, self.placement.packet(current.proprio, 0))
                return value
            torch.cuda.synchronize()
            start = time.perf_counter()
            step = 8 * chunk
            packet = self.placement.packet(current.proprio, step)
            if packet is None:
                value = direct_policy.Policy.action(self, current, seed)
            else:
                if len(packet) < 8:
                    value = self.runtime.predict_action(current, seed + chunk).copy()
                    value[:len(packet)] = packet
                else:
                    value = packet.astype(np.float64)
                self.calls += 1
                torch.cuda.synchronize()
                self.latencies.append(time.perf_counter() - start)
            self.trace.append(dict(k=step, skill_commands=0 if packet is None else len(packet),
                                   sha=direct_policy.array_hash(value),
                                   native_seed=seed + chunk if packet is None or len(packet) < 8 else None))
            return value

    policy = LivePlacement(base.ext, base.coeff, base.cal, base.bank, base.names)
    policy.arm = 'base'
    policy.placement_banks = {}
    for task in range(10):
        split = read(offline.LIBRARY / f'task_{task}/verified.json')
        windows, bank = offline.exemplars(task, split)
        assert all(min(items) >= 8 for items in windows.values())
        policy.placement_banks[task] = windows, bank, split['names']
    return policy


def stored_case(camera, case, witness, arm):
    found = [path for path in OUTPUT.glob(f"GPU_*/{case['case_id']}/{arm}/retrieval/verified.json")
             if path.stat().st_size > 0]
    if not found:
        return None
    path, = found
    result = camera.runner.checked_arm(path, case, sha(LOCK))
    assert result['variant'] == arm and result['first'] == witness
    return result


def run(slot):
    import fcntl
    import torch
    from research_week_20261204.camera_geometry_gate import camera_closedloop as camera

    lock, cases, witnesses = get_cases()
    old_plan = read(Path(lock['prior_lock']))
    _, _, _, _, plan = camera.inputs()
    assert plan['checkpoint'] == lock['checkpoint']
    allocation = camera.runner.old.live_allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    OUTPUT.mkdir(exist_ok=True)
    out = OUTPUT / f"GPU_{allocation['JobId']}"
    out.mkdir()
    count = 0
    with (
        torch.no_grad(),
        (OUTPUT / f'shard_{slot}.lock').open('a') as guard,
        camera.policy_for(plan, camera.read(camera.LOCK)['threshold']) as base,
    ):
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        policy = policy_from(base)
        with camera.runner.renderer(out / 'renderer', base.ext.rt.mode) as (process, pipe):
            for key in lock['shards'][slot]:
                case, witness = cases[key], witnesses[key]
                expected = {arm: camera.runner.checked_arm(Path(path), case, sha(Path(lock['prior_lock'])))
                            for arm, path in lock['refs'][key].items()}
                assert all(row['first'] == witness for row in expected.values()) and lock['seed'] == old_plan['seed'] == 7
                order = ARMS if case['task_index'] % 2 == 0 else ARMS[::-1]
                remaining = [arm for arm in order if stored_case(camera, case, witness, arm) is None]
                if not remaining:
                    continue
                pipe.send(('qualify', case, witness))
                assert pipe.poll(180), 'Timed out checking the paired initial state'
                status, evidence = pipe.recv()
                assert status == 'qualified', evidence
                first = evidence['first']
                assert first == evidence['second'] == witness
                folder = out / key
                folder.mkdir()
                write(folder / 'qualified_start.json', evidence)
                for arm in remaining:
                    target = folder / arm / 'retrieval'
                    target.mkdir(parents=True)
                    policy.case, policy.dest, policy.release_arm = case, target, arm
                    policy.arm_under_test = 'retrieval'
                    policy.first_native = expected['native']['first_packet']
                    policy.expected_start = dict(observation={name: first[name] for name in camera.runner.OBSERVATION},
                                                 physics=case['CPU_warm_physics_sha256'], raw=case['raw_float64_sha256'])
                    result = camera.runner.old.run_trial(policy, process, pipe, dict(case=case, first=first), target)
                    action_file = target / 'actions.npy'
                    real = np.load(action_file, allow_pickle=False)
                    trace = policy.placement.insertions
                    attempted = [performed_release(event, real) for event in trace]
                    if attempted:
                        baseline_actions = np.load(Path(expected['retrieval']['receipt']).with_name('actions.npy'), allow_pickle=False)
                        step = attempted[0]['physical']
                        np.testing.assert_array_equal(real[:step], baseline_actions[:step])
                    else:
                        assert sha(action_file) == expected['retrieval']['assets']['actions.npy']
                    receipt = dict(execution=sha(LOCK), case=key, arm='retrieval', variant=arm, job=allocation['JobId'],
                                   first=first, choice=policy.choice, donor=policy.selected['e'], steps=result['steps'],
                                   success=result['success'], reason=result['termination_reason'], placement=attempted,
                                   assets={name: sha(target / name) for name in camera.runner.ARTIFACTS},
                                   first_packet=camera.runner.packet_trace(target / 'action_trace.jsonl', result['steps']))
                    write(target / 'verified.json', receipt)
                    assert stored_case(camera, case, witness, arm)
                    count += 1
                    print('paired direct release', key, arm, receipt['success'], len(attempted), flush=True)
    write(out / 'completed.json', dict(lock=sha(LOCK), shard=slot, scored_rollouts=count))


def report():
    from research_week_20261204.camera_geometry_gate import camera_closedloop as camera

    lock, cases, witnesses = get_cases()
    rows = []
    for key, case in cases.items():
        old = {arm: camera.runner.checked_arm(Path(path), case, sha(Path(lock['prior_lock'])))
               for arm, path in lock['refs'][key].items()}
        new = {arm: stored_case(camera, case, witnesses[key], arm) for arm in ARMS}
        assert all(new.values())
        assert all(value['first'] == witnesses[key] for value in dict(old, **new).values())
        rows.append(dict(case=key, category=case['category'], task=case['task_index'], **dict(old, **new)))
    groups = {}
    for category in ('Clean', 'Camera Viewpoints'):
        selected = [row for row in rows if row['category'] == category]
        values = [dict(task=row['task'], success=int(row['source']['success']),
                       **{arm: int(row[arm]['success']) for arm in ('native', 'retrieval', 'wait')}) for row in selected]
        groups[category] = dict(n=len(selected), scores={arm: sum(row[arm]['success'] for row in selected)
                                                      for arm in ('native', 'retrieval', *ARMS)},
                                source_paired={arm: camera.compare(values, arm) for arm in ('native', 'retrieval', 'wait')},
                                interventions={arm: sum(bool(row[arm]['placement']) for row in selected) for arm in ARMS})
    assert len(rows)*2 == lock['planned_new_rollouts']
    write(HERE / 'direct_development.json', dict(lock=sha(LOCK), groups=groups, rows=rows,
                                                  new_scored_rollouts=120, plus_training_inputs=0))
    print(groups, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'report'))
    parser.add_argument('arg', nargs='?')
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze(Path(args.arg).resolve())
    elif args.mode == 'run':
        run(int(args.arg))
    else:
        report()
