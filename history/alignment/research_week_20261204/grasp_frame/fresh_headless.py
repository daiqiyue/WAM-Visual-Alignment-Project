"""Qualify all new official starts without an observation or a policy action."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import sys

from ..heldout_reporting import qualify_headless as base
from .fresh_reservation import OUTPUT


SHARDS = 5


def design():
    locked = base.read(OUTPUT)
    assert locked['policy_rollouts'] == locked['plus_training_inputs'] == locked['scoring_outcomes_used'] == 0
    assert all(base.sha(Path(p)) == h for p,h in locked['sources'].items())
    assert len(locked['records']) == 160
    return locked


def qualify(root, shard):
    import torch
    from expanded_plus.environment import official_state
    from expanded_plus.protocol import CONFIG
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    records = design()['records']
    dest = root / f'shard_{shard}'
    dest.mkdir()
    prepare_simulator_logging(dest)
    torch.set_num_threads(1)
    sys.path.insert(0, str(base.VENDOR.parents[1]))
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    from libero.libero.envs.env_wrapper import ControlEnv

    assert Path(sys.modules[ControlEnv.__module__].__file__).resolve().is_relative_to(base.VENDOR)
    values, anchors = {}, {}
    group = sorted([case for case in records if case['task_index'] % SHARDS == shard],
                   key=lambda c: (c['category'] != 'Clean', c['case_id']))
    assert not base.missing_local(base.model_roots(group))
    for case in group:
        cid = case['case_id']
        state = official_state(case)
        first, second = [base.observe(ControlEnv, case, state, 10) for _ in range(2)]
        assert first == second, cid
        category = case['category']
        if category == 'Clean':
            anchors[cid] = first['physics']
        elif category in base.VISUAL_AND_LANGUAGE:
            assert first['physics'] == anchors[case['clean_pair']], cid
        values[cid] = dict(first, case=cid, category=category, exact_repetitions=2)
        base.write(dest / f'{cid}.json', values[cid])
        print('Verified new official physical start', cid, flush=True)
    assert len(values) == 32
    base.write(dest / 'verified.json', dict(manifest=base.sha(OUTPUT), checks=values))


def verify(root):
    locked = design()
    proofs = [base.read(root / f'shard_{i}/verified.json') for i in range(SHARDS)]
    records = {}
    for group in proofs:
        assert group['manifest'] == base.sha(OUTPUT) and not records.keys() & group['checks'].keys()
        records.update(group['checks'])
    assert set(records) == {r['case_id'] for r in locked['records']}
    counts = dict(Counter(r['category'] for r in records.values()))
    assert len(counts) == 8 and set(counts.values()) == {20}
    base.write(root / 'verified.json', dict(manifest=base.sha(OUTPUT), by_category=counts, checks=records,
        passed=160, policy_actions=0, rendered_observations=0, scored_rollouts=0, plus_training_inputs=0))
    print('All fresh official starts verified', counts, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('qualify','verify'))
    parser.add_argument('root', type=Path)
    parser.add_argument('shard', type=int, nargs='?')
    args = parser.parse_args()
    if args.mode == 'qualify':
        qualify(args.root,args.shard)
    else:
        verify(args.root)
