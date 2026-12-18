"""Measure physical placement around the two recorded arms' actual release commands."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import ALIGN, read, sha, write
from research_week_20261204.clean_appearance_router import official_failure_replay as archived


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / 'independent_registration'
SHARDS = 4


def paths(receipt):
    d = read(receipt)
    refs = {name: receipt.with_name(name + '.npy') for name in ('actions', 'initial_sim_state')}
    assert all(sha(path) == d['assets'][name+'.npy'] for name,path in refs.items())
    return dict(receipt=str(receipt), actions=str(refs['actions']), initial=str(refs['initial_sim_state']))


def freeze(job):
    source = HERE / f'proprio_GPU_{job}/verified.json'
    lock = HERE / 'proprio_development_lock.json'
    result = read(source)
    assert result['scored_rollouts'] == 40 and result['lock'] == sha(lock) and result['plus_training_inputs'] == 0
    panel = PARENT / 'execution.json'
    fit = read(panel)
    files = {source, lock, panel, Path(__file__), HERE / 'OUTCOME_REPLAY.sbatch',
             Path(archived.__file__), ALIGN / 'v149_background_contact_replay/replay.py'}
    cases = {}
    counts = Counter()
    for row in result['cases']:
        receipt = Path(row['arm'])
        assert sha(receipt) == row['sha256']
        intervention = read(receipt)
        category = intervention['category']
        counts[category] += 1
        if intervention['first_changed'] is None:
            continue
        control = Path(intervention['expected_original'])
        a, b = read(control), intervention
        assert a['first'] == b['first'] and a['success'] == b['original_success']
        cases[row['case']] = dict(spec=fit['records'][row['case']]['case'], category=category,
                                 first_changed=b['first_changed'], controls=b['interventions'],
                                 original=paths(control), residual=paths(receipt))
        for arm in ('original','residual'):
            files.update(Path(p) for p in cases[row['case']][arm].values())
    assert counts == {'Clean':20, 'Background Textures':20}
    output = HERE / f'outcome_replay_{job}.json'
    write(output, dict(sources={str(p): sha(p) for p in files}, verified_job=job, changes=cases,
                       complete_cases=counts, new_policy_rollouts=0, new_fit_examples=0))
    print('Frozen matched replay on every actually modified rollout:', len(cases), flush=True)


def capture(Trace, position, targets):
    class ReleaseTrace(Trace):
        def __init__(self, env):
            super().__init__(env)
            self.snapshots = {}

        def record(self, env, close):
            super().record(env, close)
            index = len(self.samples)-1
            if index not in targets:
                return
            for role in targets[index]:
                _, subject, receiver = role
                target = self.goals.index(list(role))
                body = self.names.index(self.subject_bodies[subject])
                relative = position(env, subject) - position(env, receiver)
                self.snapshots[index, role] = dict(relative_metres=relative.tolist(),
                    subject_bilateral=self.samples[-1][1][body] == 3, relation_satisfied=self.samples[-1][-1][target])
    return ReleaseTrace


def replay(case, environment, source, windows):
    from research_week_20261204.placement_settle.bank import position
    from v149_background_contact_replay import replay as sim

    commands = np.load(source['actions'], allow_pickle=False)
    targets = {}
    for event in windows:
        k, role = event['release_action_index'], tuple(event['role'])
        for n in (event['packet'], k, k+1, k+16):
            targets.setdefault(n,set()).add(role)

    progress = archived.progress

    def with_release(trace):
        base = progress(trace)
        measured = []
        for event in windows:
            k, role = event['release_action_index'], tuple(event['role'])
            measured.append(dict(event,
                open_command_at_release_index=bool(k in range(len(commands)) and commands[k,6] == -1),
                at_packet_start=trace.snapshots.get((event['packet'], role)),
                pre_open=trace.snapshots.get((k, role)), after_open=trace.snapshots.get((k+1, role)),
                sixteen_states_later=trace.snapshots.get((k+16, role))))
        return dict(base, release_events=measured)

    with patch.object(sim, 'Trace', capture(sim.Trace, position, targets)), patch.object(archived,'progress',with_release):
        return archived.replay(case, source, environment)


def run(plan, output, slot):
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    lock = read(plan)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    assert all(sha(Path(p)) == expected for p,expected in lock['sources'].items())
    output.mkdir()
    prepare_simulator_logging(output)
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    sys.path.insert(0,str(VENDOR))
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(VENDOR)
    torch.set_num_threads(1)
    records = {}
    for cid in sorted(lock['changes'])[slot::SHARDS]:
        value = lock['changes'][cid]
        windows = [
            dict(packet=event['step'], release_action_index=event['step']+event['before_open'],
                 role=event['enabled_role'].split('/')[1:])
            for event in value['controls'] if event['first_changed'] is not None
        ]
        assert windows
        records[cid] = {name:replay(value['spec'], env_wrapper.ControlEnv, value[name], windows)
                        for name in ('original','residual')}
        print('Verified matched simulation', cid, flush=True)
    write(output / 'verified.json', dict(lock=sha(plan), records=records, new_policy_rollouts=0))


def finish(plan, output):
    lock = read(plan)
    records, chunks = {}, {}
    for shard in range(SHARDS):
        receipt = output / f'shard_{shard}/verified.json'
        doc = read(receipt)
        assert doc['lock'] == sha(plan) and doc['new_policy_rollouts'] == 0
        assert not set(doc['records']).intersection(records)
        records.update(doc['records'])
        chunks[str(receipt)] = sha(receipt)
    assert set(records) == set(lock['changes'])
    counts = {}
    for cid,row in records.items():
        category = lock['changes'][cid]['category']
        counter = counts.setdefault(category,Counter())
        old, new = row['original'], row['residual']
        counter.update(cases=1, gained=new['outcome'] > old['outcome'], lost=old['outcome'] > new['outcome'])
        for a,b in zip(old['release_events'],new['release_events'],strict=True):
            before, after = a['pre_open'], b['pre_open']
            if before is None or after is None or not (a['open_command_at_release_index'] and b['open_command_at_release_index']):
                continue
            counter.update(paired_open_events=1, original_bilateral=before['subject_bilateral'], residual_bilateral=after['subject_bilateral'])
    write(output / 'verified.json', dict(lock=sha(plan), shards=chunks, changed_case_summary=counts, rows=records,
                                         new_policy_rollouts=0, new_fit_examples=0))
    print(counts, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze','run','report'))
    parser.add_argument('job', type=int)
    parser.add_argument('output', type=Path, nargs='?')
    parser.add_argument('slot', type=int, nargs='?', choices=range(SHARDS))
    args = parser.parse_args()
    plan = HERE / f'outcome_replay_{args.job}.json'
    if args.mode == 'freeze':
        freeze(args.job)
    elif args.mode == 'run':
        run(plan,args.output,args.slot)
    else:
        finish(plan,args.output)
