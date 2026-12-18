"""Capture pre-action observations to diagnose exact pairing failures only."""
from argparse import ArgumentParser
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import torch

from v33.common import ROOT, SHARED, allocation, digest, now, sha, write
from v33.evaluate import array_hash, render_server
from v34 import safe_storage

BASE = ROOT / 'alignment/v35'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v35_action_prioritized_alignment'


def main():
    parser = ArgumentParser()
    parser.add_argument('--case', default='clean_t00_i07')
    parser.add_argument('--label', required=True)
    args = parser.parse_args()
    allocation()
    safe_storage.BASE = BASE
    safe_storage.storage_check(10_000_000)
    plan = json.loads((BASE / 'training_plan.json').read_text())
    assert digest({k: v for k, v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    case = next(row for row in plan['evaluation']['cases'] if row['case_id'] == args.case)
    destination = ASSETS / 'pairing_diagnostic' / args.label
    destination.mkdir(parents=True, exist_ok=False)
    expected_path = ROOT / 'alignment/v34/evaluation_models.json'
    canonical = SHARED / 'assets/cosmos_visual_alignment/v34_action_sensitive_alignment/canonical_starts' / (args.case + '.json')
    expected = json.loads(canonical.read_text())
    context = multiprocessing.get_context('spawn')
    report = dict(status='running', utc=now(), job=os.environ['SLURM_JOB_ID'],
        node=os.environ.get('SLURMD_NODENAME'), case=case, canonical=str(canonical),
        no_policy_loaded=True, optimizer_updates=0, policy_actions=0, rollouts=0,
        plan_sha256=plan['identity_sha256'], source_sha256=sha(__file__),
        source_dependencies={p: sha(ROOT / p) for p in [
            'alignment/v33/evaluate.py', 'alignment/v3/evaluate.py',
            'phase1/scripts/run_diagnostic.py', 'alignment/scripts/bind_egl_cuda.py']},
        allocation=allocation(), observations=[])
    shutil.copyfile(__file__, destination / 'probe_pairing.py')
    write(destination / 'status.json', report)
    torch.set_num_threads(8)
    for repeat in range(2):
        out = destination / f'repeat{repeat}'
        out.mkdir()
        parent, child = context.Pipe()
        process = context.Process(target=render_server,
            args=(child, case['suite'], str(out), 'warm_theia'))
        process.start()
        child.close()
        try:
            parent.send(('trial', case['spec'], str(out)))
            assert parent.poll(180), 'Pre-action initialization timeout; no policy result'
            message = parent.recv()
            assert message[0] == 'action', message
            current = message[1]
            state = np.load(out / 'initial_sim_state.npy', allow_pickle=False)
            actual = dict(image_sha256=array_hash(current.image), wrist_sha256=array_hash(current.wrist_image),
                proprio_sha256=array_hash(current.proprio), instruction=current.instruction,
                post_warmup_simulator_state_sha256=array_hash(state))
            np.savez_compressed(out / 'initial_observation.npz', image=current.image,
                                wrist=current.wrist_image, proprio=current.proprio)
            observation = dict(repeat=repeat, actual=actual, expected=expected,
                equality={key: actual[key] == expected[key] for key in actual},
                raw_state_guard=json.loads((out / 'raw_initial_state_guard.json').read_text()))
            report['observations'].append(observation)
            write(out / 'comparison.json', observation)
            write(destination / 'status.json', report)
        finally:
            process.terminate()
            process.join(10)
            parent.close()
    report.update(status='completed', finished_utc=now(),
        repeated_observations_bitwise_equal=report['observations'][0]['actual'] == report['observations'][1]['actual'],
        GPU_inventory=subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid,driver_version',
                                              '--format=csv,noheader'], text=True))
    write(destination / 'status.json', report)
    write(BASE / 'failures/preaction_pairing_7020357' / (args.label + '.json'),
          dict(status='completed', evidence=str(destination / 'status.json'),
               equality=[r['equality'] for r in report['observations']], job=report['job']))
    print(json.dumps(dict(status='completed', evidence=str(destination),
                          equality=[r['equality'] for r in report['observations']])) , flush=True)


if __name__ == '__main__':
    main()
