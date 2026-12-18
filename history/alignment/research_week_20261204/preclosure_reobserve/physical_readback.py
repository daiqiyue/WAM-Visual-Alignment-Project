"""Replay every actual pre-closure takeover from the frozen development comparison."""

import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from ..clean_appearance_router import official_failure_replay as physics
from ..first_grasp_gate.physical_readback import trial
from .development import HERE, LOCK, checked, read, sha, trials, write


SUMMARY = HERE / 'development_verified.json'
SMOKE_CASE = 'plus_long_0663_i43'
SMOKE_ARM = 'current_aligned_head'


def replay_case(item, intervention, env, temp):
    case = item['case']
    source_path = Path(item['reference'])
    source, original_paths = trial(source_path)
    assert source['case'] == intervention['case'] == case['case_id']
    assert source['success'] == item['success']
    folder = Path(temp) / case['case_id'] / intervention['arm']
    folder.mkdir(parents=True)
    prefix = intervention['entry'].rsplit('/', 1)[0]
    with ZipFile(intervention['archive']) as archive:
        for name, digest in intervention['assets'].items():
            path = folder / name
            path.write_bytes(archive.read(f'{prefix}/{name}'))
            assert sha(path) == digest
    recorded, paths = trial(folder / 'verified.json')
    assert recorded['first'] == source['first']
    assert recorded['case'] == source['case'] and recorded['success'] == intervention['success']
    previous = np.load(original_paths['actions'], allow_pickle=False)
    changed = np.load(paths['actions'], allow_pickle=False)
    expected_change = intervention['switch']
    steps = min(len(previous), len(changed))
    different = np.flatnonzero(np.any(previous[:steps] != changed[:steps], axis=1))
    first_change = int(different[0]) if len(different) else None
    assert steps > expected_change and (first_change is None or first_change >= expected_change)
    before = physics.replay(case, original_paths, env)
    after = physics.replay(case, paths, env)
    return dict(case=case['case_id'], category=item['category'], arm=intervention['arm'],
                switch=expected_change, first_action_change=first_change,
                target=next(row['role'] for row in intervention['checks'] if row['tick'] == expected_change),
                original=before, takeover=after, reference_sha256=sha(source_path),
                intervention_sha256=intervention['assets']['verified.json'])


def run(mode, output, smoke=None):
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    assert not output.exists()
    plan = checked()
    if mode == 'smoke':
        recorded = trials()
        arms = [recorded[SMOKE_CASE, SMOKE_ARM]]
        summary = None
    else:
        summary = read(SUMMARY)
        assert summary['lock'] == sha(LOCK) and summary['direct'] == 442
        assert {row['case'] for row in summary['rows']} == plan['cases'].keys()
        arms = [record for row in summary['rows'] for arm in row['arms'].values()
                if (record := arm['source']) is not None and record['switch'] is not None]
    cached = None
    if smoke:
        prior = read(smoke)
        assert prior['source'] == sha(Path(__file__)) and prior['lock'] == sha(LOCK)
        cached, = prior['rows']
        assert (cached['case'], cached['arm']) == (SMOKE_CASE, SMOKE_ARM)
    prepare_simulator_logging(output.parent)
    sys.path.insert(0, str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    torch.set_num_threads(1)
    from libero.libero.envs.env_wrapper import ControlEnv

    rows = []
    with TemporaryDirectory() as temp:
        for record in arms:
            if cached and (record['case'], record['arm']) == (SMOKE_CASE, SMOKE_ARM):
                assert cached['intervention_sha256'] == record['assets']['verified.json']
                assert cached['reference_sha256'] == sha(Path(plan['cases'][SMOKE_CASE]['reference']))
                row = cached
            else:
                row = replay_case(plan['cases'][record['case']], record, ControlEnv, temp)
            rows.append(row)
            print('Takeover physics', row['case'], row['arm'], row['first_action_change'],
                  row['original']['outcome'], row['takeover']['outcome'], flush=True)
    write(output, dict(lock=sha(LOCK), source=sha(Path(__file__)), rows=rows,
                       summary=sha(SUMMARY) if summary else None,
                       plus_training_inputs=0, new_policy_rollouts=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('smoke', 'all'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--smoke', type=Path)
    args = parser.parse_args()
    run(args.mode, args.output, args.smoke)
