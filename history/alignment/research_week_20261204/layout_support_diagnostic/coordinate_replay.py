"""Locate stage changes after the single-coordinate controller intervention."""

import os
from pathlib import Path
import sys

from .coordinate_trial import LOCK
from ..camera_geometry_gate.qualify import read, sha, write
from ..clean_appearance_router import official_failure_replay as replay


HERE = Path(__file__).resolve().parent
TRIAL = HERE / 'coordinate_GPU_7600512/verified.json'


def run():
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    trial, plan = read(TRIAL), read(LOCK)
    assert trial['lock'] == sha(LOCK) and trial['new_rollouts'] == 4 and not trial['plus_training_inputs']
    out = HERE / f"coordinate_replay_CPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    prepare_simulator_logging(out)
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    sys.path.insert(0, str(VENDOR))
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(VENDOR)
    torch.set_num_threads(1)
    sources = {str(p): sha(p) for p in (TRIAL, LOCK, Path(replay.__file__), Path(__file__))}
    rows = {}
    for item in trial['cases']:
        cid = item['case']
        cell = plan['cases'][cid]
        spec = cell['case']
        rows[cid] = {}
        paths = {'native': Path(cell['archived']['native']), 'original': Path(item['original_receipt']),
                 'wider_grid': Path(item['modified_receipt'])}
        for arm, path in paths.items():
            source = read(path)
            assert source['case'] == cid and source['first']['post_warmup_simulator_state_sha256'] == item['initial_state']
            files = {key: path.with_name(name) for key, name in
                     (('actions', 'actions.npy'), ('initial', 'initial_sim_state.npy'))}
            for f in files.values():
                assert sha(f) == source['assets'][f.name]
            sources.update({str(p): sha(p) for p in (path, *files.values())})
            result = replay.replay(spec, dict(receipt=str(path), **files), env_wrapper.ControlEnv)
            assert bool(result['outcome']) == source['success']
            rows[cid][arm] = result
            print('Completed exact stage replay', cid, arm, flush=True)
    assert len(rows) == 2 and all(len(v) == 3 for v in rows.values())
    write(out / 'verified.json', dict(sources=sources, rows=rows, archived_replays=6, plus_training_inputs=0,
                                      rendered_observations=0, new_policy_rollouts=0, new_actions=0))


if __name__ == '__main__':
    run()
