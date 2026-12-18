"""Verify the sealed fresh panel's physical starts without executing policy actions."""

import argparse
from collections import Counter
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from ..heldout_reporting import qualify_headless as reset
from .reserve import CAPACITY, HERE, OUTPUT


OUT = HERE/'fresh_physics'
RECOVERY = Path('/path/to/home/.codex/visualizations/2026/10/25/'
                'report-directory/cosmos_wrist_guard_dec07')
SHARDS = 5


def proof_path(relative='verified.json'):
    local = OUT/relative
    return local if local.is_file() and local.stat().st_size else RECOVERY/'fresh_physics'/relative


def checked():
    manifest = reset.read(OUTPUT)
    assert manifest['capacity'] == reset.sha(CAPACITY)
    assert manifest['policy_rollouts'] == manifest['scoring_outcomes_used'] == manifest['plus_training_inputs'] == 0
    assert all(reset.sha(Path(path)) == digest for path,digest in manifest['sources'].items())
    return manifest


def qualify(shard):
    import torch
    from expanded_plus.environment import official_state
    from expanded_plus.protocol import CONFIG
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    manifest = checked()
    assert 0 <= shard < SHARDS
    records = sorted((case for case in manifest['records'] if case['task_index'] % SHARDS == shard),
                     key=lambda case: (case['category'] != 'Clean', case['case_id']))
    assert records
    missing = reset.missing_local(reset.model_roots(records))
    assert not missing, missing
    sys.path.insert(0, str(reset.VENDOR.parents[1]))
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)

    torch.set_num_threads(1)
    results, anchors = {}, {}
    with TemporaryDirectory(dir='/tmp') as folder:
        prepare_simulator_logging(folder)
        from libero.libero.envs.env_wrapper import ControlEnv

        assert Path(sys.modules[ControlEnv.__module__].__file__).resolve().is_relative_to(reset.VENDOR)
        for case in records:
            cid = case['case_id']
            raw = official_state(case)
            first = reset.observe(ControlEnv, case, raw, 10)
            second = reset.observe(ControlEnv, case, raw, 10)
            assert first == second, cid
            if case['category'] == 'Clean':
                anchors[cid] = first['physics']
            elif case['category'] in reset.VISUAL_AND_LANGUAGE:
                assert first['physics'] == anchors[case['clean_pair']], cid
            results[cid] = dict(first, case=cid, category=case['category'], exact_repetitions=2)
            print('Fresh physical reset verified', cid, flush=True)
    dest = RECOVERY/'fresh_physics'/f'shard_{shard}'
    dest.mkdir(parents=True, exist_ok=True)
    reset.write(dest/'verified.json', dict(manifest=reset.sha(OUTPUT), checks=results,
                scored_rollouts=0, policy_actions=0, rendered_observations=0, plus_training_inputs=0))


def finish():
    manifest, checks = checked(), {}
    for shard in range(SHARDS):
        result = reset.read(proof_path(f'shard_{shard}/verified.json'))
        assert result['manifest'] == reset.sha(OUTPUT) and not checks.keys() & result['checks'].keys()
        assert all(result[key] == 0 for key in ('scored_rollouts', 'policy_actions',
                                                'rendered_observations', 'plus_training_inputs'))
        checks.update(result['checks'])
    assert checks.keys() == {c['case_id'] for c in manifest['records']}
    groups = Counter(c['category'] for c in checks.values())
    assert groups == manifest['categories']
    finish_path = RECOVERY/'fresh_physics/verified.json'
    finish_path.parent.mkdir(parents=True, exist_ok=True)
    reset.write(finish_path, dict(manifest=reset.sha(OUTPUT), checks=checks, categories=groups,
                scored_rollouts=0, policy_actions=0, rendered_observations=0, plus_training_inputs=0))
    print('Fresh physical starts verified', len(checks), dict(groups), flush=True)


def ensure(shard):
    proof = proof_path(f'shard_{shard}/verified.json')
    if not proof.is_file():
        qualify(shard)
        return
    result = reset.read(proof)
    assert result['manifest'] == reset.sha(OUTPUT)
    assert result['scored_rollouts'] == result['policy_actions'] == result['rendered_observations'] == 0
    print('Preserved existing fresh physical proof', shard, len(result['checks']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('qualify', 'ensure', 'finish'))
    parser.add_argument('shard', type=int, nargs='?')
    args = parser.parse_args()
    if args.mode == 'qualify':
        qualify(args.shard)
    elif args.mode == 'ensure':
        ensure(args.shard)
    else:
        finish()
