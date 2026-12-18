"""Verify the larger panel's official assets and twice-reset simulator states."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import sys
from unittest.mock import patch

from . import qualify_headless as existing, reserve_broad_confirmation as reservation


read, sha, write = existing.read, existing.sha, existing.write
SHARDS = 5


def locked():
    design = read(reservation.LOCK)
    assert design['scored_rollouts'] == design['scoring_outcomes_used'] == design['plus_training_inputs'] == 0
    assert design['policy_arms'] == ['native', 'router'] and len(design['cases']) == 320
    assert all(sha(Path(path)) == digest for path, digest in design['sources'].items())
    return design


def stage(root):
    design = locked()
    publish = existing.publish

    def archive_new_panel(directory, files, _scope, receipt, **options):
        return publish(directory, files, 'broad_long_scene_assets', receipt, **options)

    with patch.object(existing, 'publish', archive_new_panel):
        result = existing.stage(design['cases'], root)
    assert not existing.missing_local(existing.model_roots(design['cases']))
    write(root / 'assets_verified.json', dict(manifest=sha(reservation.LOCK), result=result, policy_actions=0))


def qualify(root, shard):
    import torch
    from expanded_plus.environment import official_state
    from expanded_plus.protocol import CONFIG
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    design = locked()
    assert read(root / 'assets_verified.json')['manifest'] == sha(reservation.LOCK)
    output = root / f'shard_{shard}'
    output.mkdir()
    prepare_simulator_logging(output)
    torch.set_num_threads(1)
    sys.path.insert(0, str(existing.VENDOR.parents[1]))
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(existing.VENDOR)
    cases = sorted((c for c in design['cases'] if c['task_index'] % SHARDS == shard),
                   key=lambda c: (c['category'] != 'Clean', c['case_id']))
    all_checks, anchors = {}, {}
    for case in cases:
        cid = case['case_id']
        state = official_state(case)
        first, second = [existing.observe(env_wrapper.ControlEnv, case, state, 10) for _ in range(2)]
        assert first == second, cid
        if case['category'] == 'Clean':
            anchors[cid] = first['physics']
        elif case['category'] in existing.VISUAL_AND_LANGUAGE:
            assert first['physics'] == anchors[case['clean_pair']], cid
        result = dict(first, case=cid, category=case['category'], exact_repetitions=2)
        write(output / f'{cid}.json', result)
        all_checks[cid] = result
        print('Verified twice-reset physical start', cid, flush=True)
    assert len(all_checks) == 64
    write(output / 'verified.json', dict(manifest=sha(reservation.LOCK), checks=all_checks))


def verify(root):
    design = locked()
    records = {}
    identity = sha(reservation.LOCK)
    for shard in range(SHARDS):
        directory = root / f'shard_{shard}'
        proof = read(directory / 'verified.json')
        assert proof['manifest'] == identity
        for cid, check in proof['checks'].items():
            assert cid not in records and read(directory / f'{cid}.json') == check
            records[cid] = check
    assert set(records) == {c['case_id'] for c in design['cases']}
    counts = dict(Counter(r['category'] for r in records.values()))
    assert len(counts) == 8 and set(counts.values()) == {40}
    write(root / 'verified.json', dict(manifest=identity, by_category=counts, checks=records,
                                        passed=320, policy_actions=0, rendered_observations=0,
                                        scored_rollouts=0, plus_training_inputs=0))
    print('Physical starts verified twice', counts, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('stage', 'qualify', 'verify'))
    parser.add_argument('root', type=Path)
    parser.add_argument('shard', type=int, nargs='?', choices=range(SHARDS))
    args = parser.parse_args()
    if args.mode == 'qualify':
        qualify(args.root, args.shard)
    else:
        {'stage': stage, 'verify': verify}[args.mode](args.root)
