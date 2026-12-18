"""Verify and execute the locked six-perturbation LIBERO-Plus comparison."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager, ExitStack
import fcntl
import json
import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import traceback

import numpy as np
import torch

from expanded_plus.environment import bind_renderer, initialized, signature
from expanded_plus.protocol import BASE as EXPANDED_BASE, checked as checked_official
from expanded_plus.rollout import Proxy, drive
from research_week_20261204.scene_retrieval_alignment import direct as old
from research_week_20261204.scene_retrieval_alignment import full_panel as panel
from .appearance import pack
from .expanded_transport import TransportPolicy
from .fresh_panel_plan import ARMS, HERE, LOCK, checked_lock


COMPARISON = HERE / 'expanded_comparison_lock.json'
EXECUTION = HERE / 'expanded_execution.json'
TRANSPORT = HERE / 'expanded_transport_7583705/verified.json'
SHARDS = 7
CAMERAS = ('image_sha256', 'wrist_sha256')
OBSERVATION = (*CAMERAS, 'proprio_sha256', 'instruction')
ARTIFACTS = ('metadata.json', 'reset.json', 'actions.npy', 'initial_sim_state.npy',
             'first_actor_input.json', 'raw_initial_state_guard.json', 'canonical_start_guard.json',
             'action_trace.jsonl')


def freeze():
    assert not EXECUTION.exists() and not list(HERE.glob('expanded_run_*'))
    manifest, _, _, _ = locked_inputs()
    receipt = panel.read(TRANSPORT)
    assert (receipt['short_action_trials'], receipt['heldout_cases'], receipt['scoreable_rollouts']) == (9, 0, 0)
    assert receipt['plan'] == panel.sha(LOCK)
    renderer_source = EXPANDED_BASE / 'rollout.py'
    assert receipt['source'] == panel.sha(HERE / 'expanded_transport.py')
    assert receipt['renderer'] == panel.sha(renderer_source)
    sources = (Path(__file__), TRANSPORT, renderer_source, HERE / 'expanded_transport.py',
               HERE / 'EXPANDED_PANEL.sbatch', HERE / 'expanded_panel_report.py',
               HERE / 'EXPANDED_PANEL_REPORT.sbatch')
    case_ids = [c['case'] for c in manifest['cases']]
    panel.write(EXECUTION, dict(study=panel.sha(COMPARISON), fresh=panel.sha(LOCK),
        sources={str(path): panel.sha(path) for path in sources},
        shards=[case_ids[slot::SHARDS] for slot in range(SHARDS)],
        pair_order='Native first, then retrieval and router in the fixed task-parity order.',
        first_observation='Before action, observe two exact local resets. Compare official witness fields '
                          'apart from camera pixels. All three actors must match the same live RGB hashes. '
                          'When resuming a partial observation, retain its exact anchor.',
        outcome='Execute all three policies. Keep true 520 step-limit outcomes. '
                'Infrastructure failures receive no score.',
        videos='Store numeric actions and evidence with simulator-rendered observation hashes. '
               'The frozen transport and control use live images during execution.'))


def locked_inputs():
    manifest, policy_plan = panel.read(COMPARISON), checked_lock()
    assert manifest['train_clean_only'] and manifest['new_policy_scores_for_this_selection'] == 0
    assert all(panel.sha(Path(path)) == expected for path, expected in manifest['sources'].items())
    assert manifest['policy_checkpoint_identity'] == policy_plan['checkpoint']
    assert manifest['weights_file_identity'] == panel.sha(Path(policy_plan['weights']))
    assert manifest['arms'] == list(ARMS) and (manifest['policy_seed'], manifest['warmup_steps'], manifest['max_steps']) == (7, 10, 520)
    official = checked_official()
    readiness = panel.read(EXPANDED_BASE / 'readiness_proven.json')
    assert readiness['protocol_sha256'] == official['identity_sha256'] and readiness['new_policy_rollouts'] == 0
    provided = {case['case_id']: case for case in official['cases']}
    cases, witnesses = {}, {}
    for declaration in manifest['cases']:
        cid = declaration['case']
        case = provided[cid]
        assert cid not in cases
        assert (case['task_index'], case['category'], case['init_state_id'], case.get('official_id')) == (
            declaration['task'], declaration['category'], declaration['init'], declaration['official_id'])
        row = readiness['rows'][cid]
        witness = row['first']
        assert row['status'] == 'passed' and row['repeated_exact'] and row['repeated'] == witness
        assert row['raw_float64_sha256'] == case['raw_float64_sha256'] == declaration['official_raw_state_sha256']
        assert witness['post_warmup_simulator_state_sha256'] == case['CPU_warm_physics_sha256'] == declaration['warm_state_sha256']
        assert case['seed'] == manifest['policy_seed'] and not witness['goal_before_policy']
        cases[cid], witnesses[cid] = case, witness
    assert len(cases) == 140 and manifest['estimated_new_scored_rollouts'] == len(cases) * len(ARMS)
    coverage = Counter((case['task_index'], case['category']) for case in cases.values())
    assert len(coverage) == 70 and set(coverage.values()) == {2}
    assert sum(c['no_known_variant_name_overlap'] is True for c in manifest['cases']) == 113
    return manifest, policy_plan, cases, witnesses


def checked_execution(cases):
    execution = panel.read(EXECUTION)
    assert execution['study'] == panel.sha(COMPARISON) and execution['fresh'] == panel.sha(LOCK)
    assert all(panel.sha(Path(path)) == expected for path, expected in execution['sources'].items())
    assert execution['shards'] == [list(cases)[slot::SHARDS] for slot in range(SHARDS)]
    return panel.sha(EXECUTION), execution['shards']


def live_signature(env_type, case, witness):
    captures = []
    for _ in range(2):
        with initialized(env_type, case, 10) as (env, obs):
            captures.append(signature(env, obs, case))
    first, second = captures
    assert first == second, f"Two live resets differ in {[key for key in first if first[key] != second[key]]}"
    assert not first['goal_before_policy']
    mismatched = [key for key in witness if key not in CAMERAS and first[key] != witness[key]]
    assert not mismatched, f'Live reset differs from official witness on {mismatched}'
    return dict(first=first, second=second, differs_from_archived_rgb=[key for key in CAMERAS if first[key] != witness[key]])


def render_trial(env_type, proxy, case, dest, canonical):
    started = time.monotonic()
    with initialized(env_type, case, 10) as (env, obs):
        start = signature(env, obs, case)
        panel.write(dest / 'canonical_start_guard.json', dict(passed=start == canonical, actual=start, expected=canonical))
        assert start == canonical, f"Trial reset differs in {[key for key in start if start[key] != canonical[key]]}"
        np.save(dest / 'initial_sim_state.npy', env.get_sim_state())
        panel.write(dest / 'raw_initial_state_guard.json', dict(passed=True, source=case['state_path'],
            requested_init_state_id=case['init_state_id'], float64_sha256=case['raw_float64_sha256']))
        actions, success, reason = drive(env, obs, proxy, start['instruction'], case['seed'], 520, frames=None)
    np.save(dest / 'actions.npy', np.asarray(actions))
    return dict(status='completed', case_id=case['case_id'], steps=len(actions), success=success,
                termination_reason=reason, seconds=time.monotonic() - started)


def render_worker(pipe, directory, mode):
    try:
        _, env_type = bind_renderer(directory)
        while True:
            message = pipe.recv()
            command = message[0]
            if command == 'stop':
                return
            if command == 'qualify':
                _, case, witness = message
                pipe.send(('qualified', live_signature(env_type, case, witness)))
            else:
                assert command == 'trial'
                _, spec, path = message
                result = render_trial(env_type, Proxy(pipe, mode), spec['case'], Path(path), spec['first'])
                pipe.send(('result', result))
    except EOFError:
        return
    except Exception:
        try:
            pipe.send(('error', traceback.format_exc()))
        except OSError:
            pass
    finally:
        pipe.close()


@contextmanager
def renderer(directory, mode):
    ctx = mp.get_context('spawn')
    parent, child = ctx.Pipe()
    process = ctx.Process(target=render_worker, args=(child, directory, mode))
    process.start()
    child.close()
    try:
        yield process, parent
    finally:
        if process.is_alive():
            try:
                parent.send(('stop',))
            except OSError:
                pass
        parent.close()
        process.join(10)
        if process.is_alive():
            process.terminate()
            process.join(10)


def packet_trace(path, steps):
    packets = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(packets) == (steps + 7) // 8
    for index, row in enumerate(packets):
        assert (row['chunk'], row['counter_before'], row['video_seed'], row['action_seed']) == (index, index, 7 + index, 8 + index)
        assert row['all_finite'] and row['shape'] == [8, 7]
    return packets[0]['action_sha256']


def checked_arm(path, case, identity):
    record = panel.read(path)
    assert record['execution'] == identity and record['case'] == case['case_id'] and record['arm'] == path.parent.name
    assert record['assets'].keys() == set(ARTIFACTS)
    assert all(panel.sha(path.with_name(name)) == digest for name, digest in record['assets'].items())
    meta = panel.read(path.with_name('metadata.json'))
    assert meta['case_id'] == case['case_id'] and meta['status'] == 'completed' and meta['reset_and_all_chunk_seeds_verified']
    assert type(meta['success']) is bool and 1 <= meta['steps'] <= 520
    assert (meta['steps'], meta['success'], meta['termination_reason']) == (record['steps'], record['success'], record['reason'])
    if meta['success']:
        assert meta['termination_reason'] == 'simulator_success'
    else:
        assert meta['termination_reason'] == 'simulator_done' or (meta['termination_reason'] == '520_step_limit' and meta['steps'] == 520)
    reset = panel.read(path.with_name('reset.json'))
    assert reset['counter'] == reset['action_chunk_index'] == reset['reference_cache_entries_after'] == 0 and reset['RNG_seed'] == 7
    guard = panel.read(path.with_name('canonical_start_guard.json'))
    assert guard['passed'] and guard['actual'] == guard['expected'] == record['first']
    raw = panel.read(path.with_name('raw_initial_state_guard.json'))
    assert raw['passed'] and raw['source'] == case['state_path'] and raw['requested_init_state_id'] == case['init_state_id']
    assert raw['float64_sha256'] == case['raw_float64_sha256']
    start = np.load(path.with_name('initial_sim_state.npy'), allow_pickle=False)
    assert old.array_hash(start) == case['CPU_warm_physics_sha256'] == record['first']['post_warmup_simulator_state_sha256']
    assert panel.read(path.with_name('first_actor_input.json')) == {key: record['first'][key] for key in OBSERVATION}
    assert packet_trace(path.with_name('action_trace.jsonl'), meta['steps']) == record['first_packet']
    actions = np.load(path.with_name('actions.npy'), allow_pickle=False)
    assert actions.shape == (meta['steps'], 7) and np.isfinite(actions).all() and np.isin(actions[:, 6], (-1, 1)).all()
    assert record['choice'] in ('native', 'retrieval') and (record['arm'] == 'router' or record['choice'] == record['arm'])
    return dict(record, receipt=str(path))


def checked_arms(case, identity):
    rows = {}
    for arm in ARMS:
        matches = list(HERE.glob(f"expanded_run_*/{case['case_id']}/{arm}/verified.json"))
        if matches:
            path, = matches
            rows[arm] = checked_arm(path, case, identity)
    if rows:
        assert 'native' in rows and all(row['first'] == rows['native']['first'] for row in rows.values())
    if len(rows) == 3:
        router = rows['router']; chosen = rows[router['choice']]
        assert all(router[key] == chosen[key] for key in ('success', 'steps', 'reason', 'first_packet'))
        assert all(router['assets'][key] == chosen['assets'][key] for key in ('actions.npy', 'action_trace.jsonl'))
    return rows


def run_case(case, witness, policy, process, pipe, case_out, identity, allocation):
    rows = checked_arms(case, identity)
    pipe.send(('qualify', case, witness))
    assert pipe.poll(180), 'Timed out waiting for the two pre-action resets'
    signal, evidence = pipe.recv()
    if signal == 'error':
        raise RuntimeError(evidence)
    assert signal == 'qualified'
    canonical = evidence['first']
    assert canonical == evidence['second']
    if rows:
        assert canonical == rows['native']['first'], 'Retained arms require their actual original start'
    case_out.mkdir(exist_ok=True)
    panel.write(case_out / 'qualified_start.json', dict(evidence, witness=witness))
    policy.case = case
    policy.expected_start = dict(observation={key: canonical[key] for key in OBSERVATION},
                                 physics=case['CPU_warm_physics_sha256'], raw=case['raw_float64_sha256'])
    policy.first_native = rows['native']['first_packet'] if rows else None
    order = ARMS if case['task_index'] % 2 == 0 else ('native', 'router', 'retrieval')
    for arm in order:
        if arm in rows:
            continue
        dest = case_out / arm
        dest.mkdir()
        policy.dest, policy.arm_under_test = dest, arm
        result = old.run_trial(policy, process, pipe, dict(case=case, first=canonical), dest)
        last = packet_trace(dest / 'action_trace.jsonl', result['steps'])
        if arm == 'native':
            policy.first_native = last
        record = dict(execution=identity, case=case['case_id'], arm=arm, job=allocation['JobId'],
                      node=allocation['NodeList'], first=canonical, first_packet=last, choice=policy.choice,
                      score=policy.decision_score, steps=result['steps'], success=result['success'],
                      reason=result['termination_reason'], assets={name: panel.sha(dest / name) for name in ARTIFACTS})
        receipt = dest / 'verified.json'
        panel.write(receipt, record)
        checked_arm(receipt, case, identity)
        print('verified arm', case['case_id'], case['category'], arm, flush=True)
    assert len(checked_arms(case, identity)) == 3


@torch.no_grad()
def run(slot):
    _, plan, cases, witnesses = locked_inputs()
    identity, shards = checked_execution(cases)
    allocation = old.live_allocation()
    out = HERE / f"expanded_run_{allocation['JobId']}"
    out.mkdir()
    with (HERE / f'.expanded_shard_{slot}.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        chosen = shards[slot]
        pending = [cid for cid in chosen if len(checked_arms(cases[cid], identity)) < 3]
        panel.write(out / 'allocation.json', dict(allocation=allocation, execution=identity, shard=slot,
                    cases=chosen, pending=pending, training_updates=0))
        if pending:
            evaluate(plan, cases, witnesses, pending, out, allocation, identity)
        missing = [cid for cid in chosen if len(checked_arms(cases[cid], identity)) < 3]
        panel.write(out / 'shard.json', dict(slot=slot, completed=len(chosen) - len(missing), missing=missing))
        assert not missing, missing


def evaluate(plan, cases, witnesses, pending, out, allocation, identity):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    weights = panel.read(Path(plan['weights']))
    models = panel.read(Path(plan['ranking_models']))
    cameras = panel.read(Path(plan['camera_calibration']))['camera_calibration']
    names = panel.read(Path(plan['instruction_map']))['instruction_map']
    assert all(witnesses[cid]['instruction'] in names and witnesses[cid]['instruction'] in cameras for cid in pending)
    banks = {}
    for task in range(10):
        split, banks[task] = old.load(task)
        assert split['names'] == [entry['name'] for entry in models[str(task)]]
    with TemporaryDirectory() as scratch, ExitStack() as stack:
        features = old.Extractor(Path(scratch) / 'runtime')
        assert features.point['receipt']['sha256'] == plan['checkpoint']
        policy = TransportPolicy(features, models, cameras, banks, names)
        policy.arm = 'base'
        policy.threshold = weights['threshold']
        policy.params = {key: pack(record) for key, record in weights['models'].items()}
        channel = None
        for idx, cid in enumerate(pending):
            if channel is None:
                channel = stack.enter_context(renderer(out / f'renderer_{idx:02d}', features.rt.mode))
            process, pipe = channel
            case_out = out / cid
            try:
                run_case(cases[cid], witnesses[cid], policy, process, pipe, case_out, identity, allocation)
                print('verified pair', cid, flush=True)
            except Exception:
                case_out.mkdir(exist_ok=True)
                panel.write(case_out / 'infrastructure_error.json', dict(case=cid, score=None, error=traceback.format_exc()))
                print('infrastructure error', cid, flush=True)
                stack.close()
                channel = None
        features.verify()


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'check', 'run'))
    parser.add_argument('shard', type=int, choices=range(SHARDS), nargs='?')
    args = parser.parse_args()
    if args.command == 'freeze':
        freeze()
    elif args.command == 'check':
        _, _, cases, _ = locked_inputs()
        identity, shards = checked_execution(cases)
        print('Verified immutable inputs', identity, [len(slot) for slot in shards], flush=True)
    else:
        assert args.shard is not None
        run(args.shard)
