"""Measure the physical state immediately before native continuation."""

from argparse import ArgumentParser
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from research_week_20261204.background_placement_geometry import replay as geometry
from research_week_20261204.heldout_reporting import residual_placement_geometry as residual


HERE, read, sha, write = residual.HERE, geometry.read, geometry.sha, geometry.write
SOURCE = HERE / 'residual_handoff_readback.json'
PLAN = HERE / 'handoff_state_audit_lock.json'
SHARDS = 3


def freeze():
    probe = read(SOURCE)
    previous = read(residual.PLAN)
    assert probe['plus_training_inputs'] == probe['new_rollouts'] == 0
    assert all(sha(Path(path)) == value for path, value in probe['sources'].items())
    table = HERE / 'order_replication_results/paired.csv'
    with table.open(newline='') as stream:
        rows = {(row['case'], row['order']): row for row in csv.DictReader(stream)}
    used = {Path(__file__), SOURCE, residual.PLAN, table, Path(geometry.__file__),
            Path(geometry.archived.__file__), HERE / 'HANDOFF_STATE_AUDIT.sbatch'}
    cases = {}
    for record in probe['cases']:
        cid = record['case']
        if not record['xy_failed_contact_starts']:
            continue
        boundary = record['supported_donor_boundary']
        assert boundary is not None and boundary > 2
        original = previous['cases'][cid]['spec']
        paths = {}
        for order, outcome in record['order_success'].items():
            if order != '0' and not outcome:
                continue
            row = rows[cid, order]
            receipt = Path(row['router_receipt'])
            result = read(receipt)
            assert result['case'] == cid and result['choice'] == 'retrieval'
            assert int(result['success']) == int(row['router']) == outcome
            actions = receipt.with_name('actions.npy')
            initial = receipt.with_name('initial_sim_state.npy')
            assert all(sha(path) == result['assets'][path.name] for path in (actions, initial))
            used.update((receipt, actions, initial))
            paths[order] = dict(receipt=str(receipt), actions=str(actions), initial=str(initial), outcome=outcome)
        cases[cid] = dict(spec=original, handoff=boundary, tapes=paths,
                          goals=[entry['goal'] for entry in record['xy_failed_contact_starts']])
    assert len(cases) == 8 and sum(len(item['tapes']) for item in cases.values()) == 12
    assert sum(len(item['goals']) for item in cases.values()) == 9
    write(PLAN, dict(cases=cases, sources={str(path): sha(path) for path in sorted(used)},
                     geometry=previous['train_geometry'], scored_rollouts=0, plus_training_inputs=0))
    print('Frozen 12 archive replays for nine placement goals', sha(PLAN), flush=True)


def landmarks(trace, handoff, goals):
    states = trace.samples
    assert handoff < len(states) and trace.handoff_hash is not None
    result = []
    for goal in goals:
        position = np.asarray(trace.relative[tuple(goal)])
        reference = trace.supported[tuple(goal)]
        error = position - reference['center']
        horizontal = np.linalg.norm(error[:, :2], axis=1)
        idx = trace.goals.index(goal)
        goal_steps = [i for i, state in enumerate(states) if state[-1][idx]]
        body = trace.names.index(trace.subject_bodies[goal[1]])
        bilateral = np.asarray([bool(state[0]) and state[1][body] == 3 for state in states])
        held = np.zeros_like(bilateral)
        held[2:] = bilateral[:-2] & bilateral[1:-1] & bilateral[2:]
        result.append(dict(goal=goal, held_at_handoff=bool(held[handoff]), held_any_before_handoff=bool(held[:handoff].any()),
                           held_any_after_handoff=bool(held[handoff + 1:].any()),
                           within_xy_at_handoff=bool(horizontal[handoff] <= reference['horizontal_metres']),
                           xy_error_at_handoff_cm=100 * float(horizontal[handoff]),
                           height_error_at_handoff_cm=100 * float(abs(error[handoff, 2])),
                           first_goal_step=goal_steps[0] if goal_steps else None))
    return dict(boundary=handoff, boundary_physics=trace.handoff_hash, goals=result)


def run(root, shard):
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from evaluation_exposure.smoke_layout_reset import digest_array
    from simulator_logging import prepare_simulator_logging
    from v149_background_contact_replay import replay as sim
    from research_week_20261204.placement_settle.bank import position

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    plan = read(PLAN)
    assert all(sha(Path(path)) == digest for path, digest in plan['sources'].items())
    output = root / f'shard_{shard}'
    output.mkdir()
    prepare_simulator_logging(output)
    torch.set_num_threads(1)
    sys.path.insert(0, str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(VENDOR)
    for cid in sorted(plan['cases'])[shard::SHARDS]:
        item = plan['cases'][cid]
        spec, handoff = item['spec'], item['handoff']
        reference = plan['geometry'][str(spec['task_index'])]
        trace_base = geometry.capture(sim.Trace, position, reference)

        class HandoffTrace(trace_base):
            handoff_hash = None

            def record(self, env, close):
                super().record(env, close)
                if len(self.samples) == handoff + 1:
                    self.handoff_hash = digest_array(env.get_sim_state())

        orders = {}
        for order, paths in item['tapes'].items():
            with patch.object(sim, 'Trace', HandoffTrace), patch.object(
                geometry.archived, 'progress', lambda trace: landmarks(trace, handoff, item['goals'])
            ):
                result = geometry.archived.replay(spec, paths, env_wrapper.ControlEnv)
            assert result['outcome'] == paths['outcome']
            orders[order] = result
        assert len({r['boundary_physics'] for r in orders.values()}) == 1, cid
        write(output / f'{cid}.json', dict(case=cid, plan=sha(PLAN), orders=orders))
        print('Verified archived handoff physics', cid, len(orders), flush=True)


def report(root):
    plan = read(PLAN)
    identity = sha(PLAN)
    receipts = [read(p) for p in sorted(root.glob('shard_*/*.json'))]
    assert len(receipts) == len({r['case'] for r in receipts}) == len(plan['cases'])
    assert all(r['plan'] == identity for r in receipts)
    assert {r['case'] for r in receipts} == set(plan['cases'])
    rows = [goal for r in receipts for goal in r['orders']['0']['goals']]
    counts = Counter('held_at_handoff' if r['held_at_handoff'] else
                     ('lost_by_handoff' if r['held_any_before_handoff'] else 'not_held_before_handoff') for r in rows)
    rescue = [r for r in receipts if len(r['orders']) > 1]
    assert len(rows) == 9 and len(rescue) == 2 and sum(len(r['orders']) for r in receipts) == 12
    write(root / 'verified.json', dict(plan=identity, archived_replays=12, goals=9, handoff_states=counts,
                                       outcomes_share_exact_boundary=[r['case'] for r in rescue],
                                       rows=receipts, scored_rollouts=0, plus_training_inputs=0))
    print('Handoff states on all nine goals', dict(counts), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'report'))
    parser.add_argument('--root', type=Path)
    parser.add_argument('--shard', type=int, choices=range(SHARDS))
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze()
    elif args.mode == 'run':
        run(args.root, args.shard)
    else:
        report(args.root)
