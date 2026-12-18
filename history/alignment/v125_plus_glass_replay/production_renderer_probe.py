"""Exercise the new opt-in renderer across both completed archive regimes."""

import multiprocessing
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import torch

from v3.evaluate import run_trial
from v33.common import allocation, now, sha, write
from v114_dino_spatial_relation.closed_loop_gpu import stop_renderer

from .production_renderer import CONTRACT, checked, render_server
from .replay_gpu import checked as check_eight
from .severity1_ipc import checked as check_one
from .transport_gpu import RecordedPolicy
from .verify_cpu import BASE, read


def replay(out, worker, parent, plan, actions_path, expected):
    actions = np.load(actions_path, allow_pickle=False)
    assert actions.shape == (int(expected['steps']), 7) and np.isfinite(actions).all()
    padded = np.pad(actions, ((0, -len(actions) % 8), (0, 0)), mode='edge')
    case = plan['case']
    with tempfile.TemporaryDirectory(prefix='researcher_glass_production_') as temp:
        folder = Path(temp)
        policy = RecordedPolicy(padded, read(case['canonical_start_reference']), folder)
        start = perf_counter()
        result = run_trial(policy, worker, parent, case['spec'], folder)
        seconds = perf_counter() - start
        assert np.array_equal(np.load(folder / 'actions.npy', allow_pickle=False), actions)
        assert result['status'] == 'completed' and result['steps'] == int(expected['steps'])
        assert int(result['success']) == int(expected['success']) and result['termination_reason'] == expected['termination_reason']
        evidence = folder / 'first_observation.json'
        (out / f'{case["case_id"]}_first_observation.json').write_bytes(evidence.read_bytes())
    return dict(case=case['case_id'], steps=result['steps'], success=result['success'], deterministic_archived_actions=True,
                elapsed_seconds=seconds, terminal_reason=result['termination_reason'])


def main():
    device = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'PRODUCTION_RENDERER_{job}'
    out.mkdir()
    contract = checked(CONTRACT)
    one, eight = check_one(), check_eight()
    ref = one['archived_result']
    context = multiprocessing.get_context('spawn')
    parent, child = context.Pipe()
    worker = context.Process(target=render_server,
                             args=(child, 'plus', str(out / 'renderer'), 'exact_production_renderer', str(CONTRACT)))
    worker.start()
    child.close()
    try:
        trials = [replay(out, worker, parent, eight, eight['existing_actions'], read(eight['existing_result'])),
                  replay(out, worker, parent, one, Path(ref['metadata']).parent / 'actions.npy', ref)]
    finally:
        stop_renderer(worker, parent)
    assert worker.exitcode == 0
    evidence = read(out / 'renderer/glass_renderer_contract.json')
    assert evidence['identity_sha256'] == contract['identity_sha256'] and evidence['severities'] == [1, 8]
    write(out / 'completed.json', dict(utc=now(), job=job, status='two_exact_archived_IPC_replays',
          node=device['NodeList'], contract_sha256=sha(CONTRACT), rows=trials, new_scored_rollouts=0))


if __name__ == '__main__':
    main()
