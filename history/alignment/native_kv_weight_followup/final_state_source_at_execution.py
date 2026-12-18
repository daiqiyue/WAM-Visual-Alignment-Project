"""Read the final saved optimizer and RNG directly, without creating a policy.

Complements the original final audit (schedule, source and parameter checks)
and the GPU's actual restore test. Does not delay or modify simulator scoring.
"""

from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path

import torch

from .audit import checkpoint
from .common import BASE, done, read, sha, write
from .segments import checked
from .state_digest import digest_state


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(2)
    p = checked()
    verified = read(BASE/'training_verified.json')
    done(verified['audit_job'])
    assert verified['completed'] and verified['plan'] == p['identity_sha256']
    r = verified['result']
    segment = r['segments'][-1]
    assert sha(segment['path']) == segment['sha256']
    final = read(segment['path'])
    assert final['step'] == r['step'] == 15000
    assert final['checkpoint'] == r['checkpoint'] and final['discarded_probe_calls'] == 0
    x = checkpoint(r['checkpoint'], p, 15000)
    assert x['coverage'] == r['coverage']
    state_sha = digest_state(dict(parameters=x['parameters'], optimizer=x['optimizer'], rng=x['rng']))
    assert state_sha == final['full_training_state_sha256']
    h = hashlib.sha256()
    for name, value in x['parameters'].items():
        h.update(name.encode())
        h.update(value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    assert h.hexdigest() == final['fingerprint'] == r['fingerprint']
    names = [n for group in x['optimizer_parameter_names'] for n in group]
    ids = [i for group in x['optimizer']['param_groups'] for i in group['params']]
    assert len(names) == len(set(names)) == len(x['parameters']) == 336
    assert set(names) == set(x['parameters'])
    assert len(ids) == len(set(ids)) == len(names)
    assert set(x['optimizer']['state']) == set(ids)
    for group in x['optimizer']['param_groups']:
        assert group['lr'] == 1e-5 and tuple(group['betas']) == (.9, .95)
        assert group['weight_decay'] == 1e-8
    for state in x['optimizer']['state'].values():
        assert int(state['step']) == 15000
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                assert torch.isfinite(value).all(), key
                if key in ('exp_avg', 'exp_avg_sq'):
                    assert value.dtype == torch.float32
    proof = dict(cpu_job=os.environ['SLURM_JOB_ID'], utc=datetime.now(timezone.utc).isoformat(),
                 step=15000, plan=p['identity_sha256'], checkpoint=r['checkpoint'],
                 parameters_optimizer_rng_sha256=state_sha, full_state_sha256_exact=True,
                 trainable_parameter_fingerprint_exact=True, optimizer_moments_finite_fp32=True,
                 optimizer_state_entries=336, optimizer_step_min=15000, optimizer_step_max=15000,
                 optimizer_hyperparameters_exact=True, new_optimizer_updates=0, new_rollouts=0,
                 source_sha256=sha(Path(__file__)),
                 scope='CPU serialized-state inspection; actual next-update and physical-action tests are separate GPU evidence.')
    write(BASE/'final_state_verified.json', proof)
    snapshot = BASE/'final_state_source_at_execution.py'
    with snapshot.open('x') as stream:
        stream.write(Path(__file__).read_text())
    print('FINAL15000_FULL_SERIALIZED_STATE_VERIFIED', state_sha, flush=True)


if __name__ == '__main__':
    main()
