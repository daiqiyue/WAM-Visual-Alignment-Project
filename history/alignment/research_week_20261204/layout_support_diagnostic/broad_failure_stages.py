"""Read exact failure stages on the completed broad panel without generating new actions."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

from ..camera_geometry_gate.qualify import read, sha, write
from ..clean_appearance_router import official_failure_replay as replay


HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
HISTORY = WEEK / 'heldout_reporting'
EVIDENCE = WEEK / 'paper_evidence'
RECEIPTS = EVIDENCE / 'broad_independent_receipts.json'
BOUND = EVIDENCE / 'broad_route_headroom.json'
PANEL = HISTORY / 'broad_closed_loop_lock.json'
PLAN = HERE / 'broad_failure_stages_lock.json'
SHARDS = 7


def freeze():
    bound, receipts, panel = read(BOUND), read(RECEIPTS), read(PANEL)
    assert bound['source_sha256'] == sha(RECEIPTS)
    assert receipts['lock'] == sha(PANEL) and receipts['scored_rollouts'] == 640
    target = {r['case'] for r in bound['rows'] if r['category'] != 'Clean' and r['router'] == r['native'] == 0}
    assert len(target) == 49
    files = {p: sha(p) for p in (BOUND, RECEIPTS, PANEL, Path(__file__), Path(replay.__file__),
                                HERE / 'BROAD_FAILURE_STAGES.sbatch')}
    cases = {cid: dict(case=panel['records'][cid]['case'], paths={}) for cid in sorted(target)}
    for path, expected in receipts['receipts'].items():
        p = Path(path)
        row = read(p)
        cid = row['case']
        if cid not in cases:
            continue
        assert sha(p) == expected and not row['success'] and row['reason'] == '520_step_limit'
        assert row['execution'] == receipts['lock']
        actions, initial = p.with_name('actions.npy'), p.with_name('initial_sim_state.npy')
        for asset in (actions, initial):
            digest = sha(asset)
            assert digest == row['assets'][asset.name]
            files[asset] = digest
        phase = dict(receipt=str(p), actions=str(actions), initial=str(initial),
                     digest=files[actions], initial_digest=files[initial])
        cases[cid]['paths'][row['condition']] = phase
        files[p] = expected
    assert all(item['paths'].keys() == {'native', 'router'} for item in cases.values())
    n = sum(len({(v['digest'], v['initial_digest']) for v in item['paths'].values()}) for item in cases.values())
    write(PLAN, dict(sources={str(p): digest for p, digest in files.items()}, cases=cases,
                     distinct_archived_trajectories=n, new_policy_rollouts=0, plus_training_inputs=0,
                     scope='Post-evaluation factual replay of both observed failure paths'))
    print('Locked every shared failure', len(cases), 'unique stored action tapes', n, flush=True)


def run(root, shard):
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    plan = read(PLAN)
    assert all(sha(Path(p)) == h for p, h in plan['sources'].items() if not p.endswith('.npy'))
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
        done, actors = {}, {}
        for arm, rec in item['paths'].items():
            key = rec['digest'], rec['initial_digest']
            assert sha(Path(rec['actions'])) == key[0] and sha(Path(rec['initial'])) == key[1]
            if key not in done:
                done[key] = replay.replay(item['case'], rec, env_wrapper.ControlEnv)
            actors[arm] = done[key]
            assert actors[arm]['outcome'] == 0
        write(out / f'{cid}.json', dict(case=cid, category=item['case']['category'], actors=actors,
                                         physical_replays=len(done), plan=sha(PLAN)))
        print('Verified shared-failure replay', cid, len(done), flush=True)


def stage(goal, subjects):
    if goal['first_true_step'] is not None:
        return 'goal_reached_then_lost'
    kind, subject, *_ = goal['goal']
    item = subjects.get(subject)
    if kind.lower() not in ('in', 'on') or item is None or not item['movable']:
        return 'fixture_or_other_goal'
    if item['sustained_bilateral_closed_step'] is None:
        return 'no_stable_bilateral_contact'
    if item['moves_two_cm_step'] is None:
        return 'stable_contact_without_2cm_motion'
    return 'stable_contact_and_motion_without_goal'


def report(root):
    plan = read(PLAN)
    rows = [read(p) for p in sorted(root.glob('shard_*/plus_long_*.json'))]
    assert len(rows) == len({r['case'] for r in rows}) == 49
    assert {r['case'] for r in rows} == plan['cases'].keys()
    assert all(r['plan'] == sha(PLAN) for r in rows)
    assert sum(r['physical_replays'] for r in rows) == plan['distinct_archived_trajectories']
    totals = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        for arm, trial in row['actors'].items():
            unmet = [x for x in trial['predicates'] if not x['at_end']]
            assert unmet
            for subset in ('All', row['category']):
                totals[subset][arm]['cases'] += 1
                totals[subset][arm].update(stage(g, trial['subjects']) for g in unmet)
    files = {str(p): sha(p) for p in sorted(root.glob('shard_*/plus_long_*.json'))}
    write(root / 'verified.json', dict(plan=sha(PLAN), rows=rows, sources=files, summaries=totals,
                                      new_policy_rollouts=0, plus_training_inputs=0))
    print('Common failures verified against original archived actions', dict(totals['All']), flush=True)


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
