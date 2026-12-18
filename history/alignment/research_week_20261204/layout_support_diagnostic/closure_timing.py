"""Measure fixed-wrist counterfactuals for the first clean-demonstration grasp."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import random
import sys

import numpy as np

from ..camera_geometry_gate.qualify import ALIGN, read, sha, write
from ..clean_appearance_router import official_failure_replay as replay


HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
SOURCE = HERE / 'broad_stages_CPU_7601037/verified.json'
PHYSICS = HERE / 'broad_failure_stages_lock.json'
BANK = WEEK / 'scene_visual/bank_7557976'
LABELS = ALIGN / 'v318_original_grasp_events'
INSTRUCTIONS = WEEK / 'motion_direct/clean_motion_weights.json'
LOCK = HERE / 'closure_timing_lock.json'
SHARDS = 6
OFFSETS = (0, -8, -4, 4, 8)
MAX_OFFSET = max(map(abs, OFFSETS))


def closing_span(schedule, time):
    closed = schedule > 0
    starts = np.flatnonzero(closed & ~np.r_[False, closed[:-1]])
    ends = np.flatnonzero(~closed & np.r_[False, closed[:-1]])
    spans = [(int(left), int(right)) for left, right in zip(starts, ends) if left <= time < right]
    assert len(spans) <= 1
    if not spans:
        return None
    left, right = spans[0]
    if left < MAX_OFFSET or right-left <= MAX_OFFSET or closed[left-MAX_OFFSET:left].any():
        return None
    return left, right


def read_bank():
    evidence = {LABELS / 'verified.json': sha(LABELS / 'verified.json')}
    proof = read(LABELS / 'verified.json')
    assert proof['original_clean_only'] and proof['no_policy_updates']
    banks, events = {}, {}
    for task in range(10):
        path = BANK / f'task_{task}/library.npz'
        receipt = path.with_name('verified.json')
        split = read(receipt)
        assert split['bank'] == sha(path) and set(split['train_ids']).isdisjoint(split['val_ids'])
        with np.load(path, allow_pickle=False) as archive:
            banks[task] = {e: archive[f'e{e}_cmd'][:, 6] for e in split['train_ids']}
        original, = LABELS.glob(f'CPU_*_t{task}/completed.json')
        assert proof['sources'][str(original)] == sha(original)
        events[task] = {r['episode']: r for r in read(original)['rows']}
        evidence.update({path: split['bank'], receipt: sha(receipt), original: sha(original)})
    assert sum(map(len, banks.values())) == 308
    return banks, events, evidence


def freeze():
    source, parent = read(SOURCE), read(PHYSICS)
    assert source['plan'] == sha(PHYSICS) and len(source['rows']) == 49 and source['new_policy_rollouts'] == 0
    ids = read(INSTRUCTIONS)['instruction_map']
    bank, events, files = read_bank()
    paths = (SOURCE, PHYSICS, INSTRUCTIONS, Path(__file__), Path(replay.__file__),
             HERE / 'CLOSURE_TIMING.sbatch', HERE / 'closure_timing_protocol.md')
    files.update({p: sha(p) for p in paths})
    cases, exclusions = {}, Counter()
    for row in source['rows']:
        cid = row['case']
        item = parent['cases'][cid]
        ref = item['paths']['router']
        receipt = read(Path(ref['receipt']))
        if receipt['choice'] != 'retrieval':
            exclusions['native_path'] += 1
            continue
        task = ids[receipt['first']['instruction']]
        commands = np.load(ref['actions'], allow_pickle=False)
        assert sha(Path(ref['actions'])) == ref['digest']
        donors = [(e, seq) for e, seq in bank[task].items()
                  if len(seq) <= len(commands) and np.array_equal(seq, commands[:len(seq), 6])]
        if len(donors) != 1:
            exclusions['ambiguous_donor'] += 1
            continue
        donor, grip = donors[0]
        original = events[task][donor]
        assert original['split'] == 'train' and original['labels']
        start = min(entry['contact_step'] for entry in original['labels'])
        first = {r['target'] for r in original['labels'] if r['contact_step'] == start}
        if len(first) != 1:
            exclusions['ambiguous_goal'] += 1
            continue
        target, = first
        record = row['actors']['router']
        state = record['subjects'].get(target)
        missing = any(not q['at_end'] and q['goal'][0].lower() in ('on', 'in') and q['goal'][1] == target
                      for q in record['predicates'])
        if not missing or not state or state['sustained_bilateral_closed_step'] is not None:
            exclusions['not_a_missed_first_movable_target'] += 1
            continue
        span = closing_span(grip, start)
        if span is None:
            exclusions['no_isolated_closure_with_8_step_margin'] += 1
            continue
        left, right = span
        files.update({Path(p): sha(Path(p)) for key, p in ref.items() if key in ('receipt','actions','initial')})
        cases[cid] = dict(spec=item['case'], reference=ref, donor=donor, target=target,
                          original_close=left, original_reopen=right, donor_contact=start)
    assert len(cases) + sum(exclusions.values()) == 49
    assert cases
    write(LOCK, dict(sources={str(p): h for p, h in files.items()}, cases=cases, offsets=list(OFFSETS),
                     exclusions=exclusions, plus_training_inputs=0, new_policy_rollouts=0,
                     scope='Fixed-wrist diagnostic on previously exposed shared failures'))
    print('Locked all eligible closure windows', len(cases), dict(exclusions), flush=True)


def alter(actions, start, offset):
    result = actions.copy()
    if offset:
        left, right = sorted((start, start+offset))
        result[left:right, 6] = actions[start-1, 6] if offset > 0 else actions[start, 6]
    assert np.array_equal(result[:, :6], actions[:, :6])
    assert np.count_nonzero(result[:, 6] != actions[:, 6]) == abs(offset)
    return result


def counterfactual(environment, item, commands, observed_start):
    from expanded_plus.environment import official_state
    from evaluation_exposure.smoke_layout_reset import WARMUP, digest_array
    from v149_background_contact_replay.replay import Trace
    import torch

    spec = item['spec']
    seed = spec['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    world = environment(bddl_file_name=spec['virtual_bddl'], has_renderer=False, has_offscreen_renderer=False,
                        use_camera_obs=False)
    try:
        assert world.noise == spec['expected_noise_code']
        world.noise = 0
        world.seed(seed)
        world.reset()
        world.set_init_state(official_state(spec))
        for _ in range(10):
            world.step(WARMUP)
        first = world.get_sim_state()
        np.testing.assert_array_equal(first, observed_start)
        initial_hash = digest_array(first)
        trace = Trace(world)
        target = item['target']
        body = trace.subject_bodies[target]
        index = trace.names.index(body)
        trace.record(world, None)
        for step, cmd in enumerate(commands, 1):
            _, _, done, _ = world.step(cmd.tolist())
            trace.record(world, bool(cmd[6] > 0))
            if done or world.check_success():
                break
        progress = replay.progress(trace)
        touch = [k for k, state in enumerate(trace.samples[:item['original_reopen'] + 1])
                 if bool(state[0]) and state[1][index] == 3]
        early = next((t for t,u,v in zip(touch,touch[1:],touch[2:]) if u == t+1 and v == t+2), None)
        return dict(start=initial_hash, steps=step, outcome=bool(world.check_success()),
                    target_grasp_by_original_reopen=early, progress=progress)
    finally:
        world.close()


def run(root, shard):
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    plan = read(LOCK)
    assert all(sha(Path(p)) == h for p, h in plan['sources'].items())
    assert plan['offsets'] == list(OFFSETS)
    out = root / f'shard_{shard}'
    out.mkdir()
    prepare_simulator_logging(out)
    torch.set_num_threads(1)
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    sys.path.insert(0, str(VENDOR))
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(VENDOR)
    for cid in sorted(plan['cases'])[shard::SHARDS]:
        item = plan['cases'][cid]
        ref = item['reference']
        actions = np.load(ref['actions'], allow_pickle=False)
        initial = np.load(ref['initial'], allow_pickle=False)
        receipt = read(Path(ref['receipt']))
        observations = {}
        for offset in OFFSETS:
            modified = alter(actions, item['original_close'], offset)
            result = counterfactual(env_wrapper.ControlEnv, item, modified, initial)
            assert result['start'] == receipt['first']['post_warmup_simulator_state_sha256']
            if offset == 0:
                assert result['steps'] == receipt['steps'] and result['outcome'] == receipt['success'] is False
                goal = result['progress']['subjects'][item['target']]
                assert goal['sustained_bilateral_closed_step'] is None
            observations[str(offset)] = result
        write(out / f'{cid}.json', dict(case=cid, plan=sha(LOCK), category=item['spec']['category'],
                                       target=item['target'], arms=observations))
        print('Verified closure-timing probe', cid, {k: (v['target_grasp_by_original_reopen'], v['outcome'])
                                                    for k,v in observations.items()}, flush=True)


def report(root):
    plan = read(LOCK)
    files = sorted(root.glob('shard_*/plus_long_*.json'))
    rows = [read(p) for p in files]
    assert len(rows) == len({r['case'] for r in rows}) == len(plan['cases'])
    assert {r['case'] for r in rows} == plan['cases'].keys() and all(r['plan'] == sha(LOCK) for r in rows)
    report = {}
    for delay in map(str, OFFSETS):
        results = [r['arms'][delay] for r in rows]
        report[delay] = dict(cases=len(results), grasp_by_original_reopen=sum(r['target_grasp_by_original_reopen'] is not None
                                                                               for r in results),
                             completed_goals=sum(r['outcome'] for r in results))
    write(root / 'verified.json', dict(lock=sha(LOCK), summaries=report, rows=rows,
                                      sources={str(p): sha(p) for p in files}, headless_trajectories=len(rows)*len(OFFSETS),
                                      new_policy_rollouts=0, plus_training_inputs=0))
    print('Completed locked fixed-wrist closure timing comparison', report, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze','run','report'))
    parser.add_argument('--root', type=Path)
    parser.add_argument('--shard', type=int)
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze()
    elif args.mode == 'run':
        run(args.root, args.shard)
    else:
        report(args.root)
