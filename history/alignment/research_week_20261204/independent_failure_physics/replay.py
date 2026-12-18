"""Replay the repeated common failures of the frozen independent panel."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import sys

from research_week_20261204.camera_geometry_gate.qualify import ALIGN, read, sha, write
from research_week_20261204.clean_appearance_router import official_failure_replay as original
from research_week_20261204.independent_registration.physical_pair_readout import VISUAL, visual_pairs


HERE = Path(__file__).resolve().parent
PANEL = HERE.parent / 'independent_registration'
PLAN = HERE / 'execution.json'
SHARDS = 4


def freeze():
    execution = PANEL / 'execution.json'
    frozen = read(execution)
    identity = sha(execution)
    reports = [PANEL / f'results_{order}/verified.json' for order in (0, 1)]
    results = [read(path) for path in reports]
    arms = frozen['arms']
    records = frozen['records']
    assert all(r['lock'] == identity and r['conditions'] == arms and r['scored_rollouts'] == 560 for r in results)
    ordered_rows = {order: {row['case']: row for row in r['rows']} for order, r in enumerate(results)}
    assert all(set(rows) == set(records) and all(row['order'] == order for row in rows.values())
               for order, rows in ordered_rows.items())
    exact_pairs = visual_pairs(records)
    ood = sorted(case for case, meta in records.items() if meta['case']['category'] != 'Clean'
                 and all(not rows[case][arm] for rows in ordered_rows.values() for arm in arms))
    assert ood
    anchor_ids = {meta['cell'].split('|')[0]: case for case, meta in records.items()
                  if meta['case']['category'] == 'Clean'}
    pairs = {case: anchor_ids[records[case]['cell'].split('|')[0]] for case in ood}
    assert all(case not in exact_pairs or pairs[case] == exact_pairs[case] for case in ood)
    source_paths = {execution, *reports, Path(__file__), HERE / 'protocol.md', HERE / 'CPU.sbatch',
                    Path(original.__file__), ALIGN / 'expanded_plus/environment.py',
                    ALIGN / 'evaluation_exposure/smoke_layout_reset.py',
                    ALIGN / 'v149_background_contact_replay/replay.py',
                    ALIGN / 'vendor/LIBERO-plus/libero/libero/envs/env_wrapper.py'}
    jobs = {}
    for case in sorted(set(ood) | set(pairs.values())):
        spec = records[case]['case']
        assert spec['case_id'] == case and spec['seed'] == frozen['seed']
        orders = {}
        for order, rows in ordered_rows.items():
            row = rows[case]
            orders[str(order)] = {}
            for arm in arms:
                receipt = Path(row['receipts'][arm])
                archived = read(receipt)
                assert (archived['condition'], archived['order'], archived['execution']) == (arm, order, identity)
                assert archived['case'] == case and archived['success'] == row[arm]
                paths = {name: receipt.with_name(name + '.npy') for name in ('actions', 'initial_sim_state')}
                assert all(sha(path) == archived['assets'][name + '.npy'] for name, path in paths.items())
                source_paths.update((receipt, *paths.values()))
                orders[str(order)][arm] = dict(
                    receipt=str(receipt), actions=str(paths['actions']), initial=str(paths['initial_sim_state']),
                    key=[archived['assets']['actions.npy'], archived['first']['post_warmup_simulator_state_sha256'],
                         int(archived['success'])])
        jobs[case] = dict(spec=spec, orders=orders)
    distinct = sum(len({tuple(command['key']) for order in item['orders'].values() for command in order.values()})
                   for item in jobs.values())
    write(PLAN, dict(panel=identity, sources={str(path): sha(path) for path in sorted(source_paths)}, cases=jobs,
                     failed_to_anchor=pairs, exact_pair_ids=sorted(set(ood) & set(exact_pairs)),
                     arms=arms, distinct_replays=distinct, new_policy_rollouts=0, new_training_inputs=0))
    print(len(ood), 'common failures', len(set(pairs.values())), 'clean anchors', distinct, 'distinct commands', flush=True)


def checked():
    plan = read(PLAN)
    assert all(sha(Path(path)) == digest for path, digest in plan['sources'].items())
    assert plan['new_policy_rollouts'] == plan['new_training_inputs'] == 0
    return plan


def replay(shard, output):
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    plan = checked()
    output.mkdir()
    prepare_simulator_logging(output)
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    sys.path.insert(0, str(VENDOR))
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(VENDOR)
    torch.set_num_threads(1)
    case_ids = sorted(plan['cases'])[shard::SHARDS]
    for case in case_ids:
        record = plan['cases'][case]
        distinct = {}
        mapped = {}
        for order, commands in record['orders'].items():
            mapped[order] = {}
            for arm, paths in commands.items():
                key = tuple(paths['key'])
                if key not in distinct:
                    distinct[key] = original.replay(record['spec'], paths, env_wrapper.ControlEnv)
                mapped[order][arm] = distinct[key]
                assert mapped[order][arm]['outcome'] == key[-1]
        write(output / f'{case}.json', dict(case=case, outputs=mapped, distinct_commands=len(distinct), plan=sha(PLAN)))
        print('Exact archived replay', case, len(distinct), flush=True)


def failure_flags(actor):
    missing = [predicate for predicate in actor['predicates'] if not predicate['initially'] and not predicate['at_end']]
    final_false = [predicate for predicate in actor['predicates'] if not predicate['at_end']]
    assert final_false and actor['simultaneous_goal_step'] is None
    movable = [subject for subject in actor['subjects'].values() if subject['movable']]
    return dict(
        trials=1, movable_goal_subject_present=bool(movable),
        any_movable_bilateral_contact=any(s['sustained_bilateral_closed_step'] is not None for s in movable),
        any_movable_displacement_2cm=any(s['moves_two_cm_step'] is not None for s in movable),
        all_final_unsatisfied_goals_never_true=all(p['first_true_step'] is None for p in final_false),
        ever_true_but_lost=any(p['first_true_step'] is not None for p in final_false),
        missing_noninitial_predicates=len(missing))


def summary(root):
    plan = checked()
    results = {}
    files = {}
    for shard in range(SHARDS):
        for cid in sorted(plan['cases'])[shard::SHARDS]:
            f = root / f'shard_{shard}' / f'{cid}.json'
            result = read(f)
            assert result['case'] == cid and result['plan'] == sha(PLAN)
            files[str(f)] = sha(f)
            results[cid] = result
    assert sum(x['distinct_commands'] for x in results.values()) == plan['distinct_replays']
    exact = set(plan['exact_pair_ids'])
    by_subset = {}
    for case, anchor in plan['failed_to_anchor'].items():
        category = plan['cases'][case]['spec']['category']
        for order, actors in results[case]['outputs'].items():
            for arm, actor in actors.items():
                assert not actor['outcome']
                bounds = [category, 'all']
                if case in exact and results[anchor]['outputs'][order][arm]['outcome']:
                    assert category in VISUAL
                    bounds.extend(('exact_visual_matched_clean_success', category + ' / matched clean success'))
                for bucket in bounds:
                    by_subset.setdefault(bucket, {}).setdefault(arm, Counter()).update(failure_flags(actor))
    write(root / 'verified.json', dict(plan=sha(PLAN), physical_failures=len(plan['failed_to_anchor']),
                                      exact_visual_starts=len(exact), distinct_replays=plan['distinct_replays'],
                                      subsets=by_subset, case_receipts=files, new_policy_rollouts=0,
                                      new_training_inputs=0))
    print('Verified', plan['distinct_replays'], 'replays, all paired failure flags', by_subset['all'], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'replay', 'summary'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--shard', type=int, choices=range(SHARDS))
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze()
    elif args.mode == 'replay':
        replay(args.shard, args.out)
    else:
        summary(args.out)
