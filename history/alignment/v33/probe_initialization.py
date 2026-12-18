"""Capture an official initial observation before any policy action."""
from argparse import ArgumentParser
import json
import multiprocessing
import os
import subprocess
import numpy as np
import torch
from .common import ASSETS, allocation, load_plan, write
from .evaluate import render_server, array_hash


def main():
    parser = ArgumentParser()
    parser.add_argument('--case', required=True)
    parser.add_argument('--label', required=True)
    args = parser.parse_args()
    allocation()
    plan = load_plan()
    case = next(case for case in plan['evaluation']['cases'] if case['case_id'] == args.case)
    destination = ASSETS / 'initialization_diagnostic' / args.label / args.case
    destination.mkdir(parents=True, exist_ok=False)
    context = multiprocessing.get_context('spawn')
    parent, child = context.Pipe()
    process = context.Process(target=render_server, args=(child, case['suite'], str(destination), 'initialization_probe'))
    process.start()
    child.close()
    try:
        parent.send(('trial', case['spec'], destination))
        assert parent.poll(120), 'Initialization did not respond'
        message = parent.recv()
        assert message[0] == 'action', message
        current = message[1]
        state = np.load(destination / 'initial_sim_state.npy', allow_pickle=False)
        actual = dict(image_sha256=array_hash(current.image), wrist_sha256=array_hash(current.wrist_image),
                      proprio_sha256=array_hash(current.proprio), instruction=current.instruction,
                      post_warmup_simulator_state_sha256=array_hash(state))
        np.savez(destination / 'initial_observation.npz', image=current.image, wrist=current.wrist_image, proprio=current.proprio)
        expected = json.loads((ASSETS / 'canonical_starts' / (args.case + '.json')).read_text())
        write(destination / 'comparison.json', dict(status='completed', case=args.case, label=args.label,
              job_id=os.environ['SLURM_JOB_ID'], node=os.environ['SLURMD_NODENAME'], actual=actual, expected=expected,
              equality={key: actual[key] == expected[key] for key in actual},
              no_policy_loaded=True, no_policy_action_executed=True,
              GPU=subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid,driver_version', '--format=csv,noheader'], text=True)))
    finally:
        process.terminate()
        process.join(10)
        parent.close()


if __name__ == '__main__':
    main()
