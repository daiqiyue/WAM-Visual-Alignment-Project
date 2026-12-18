"""Admit the accelerated worker only after the real simulator shadow succeeds."""

import os
import time

from v33.common import ROOT, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v121_adapter_interpolation.evaluation import LIVE

from .replay_gpu import BASE, checked, read
from .verify_cpu import VENDOR


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    origin=read(BASE/'submission.json')['GPU_job']
    receipt=BASE/'transport_submission.json'
    contract=BASE/'qualified_renderer.json'
    end=time.monotonic()+5400
    while time.monotonic()<end:
        state,code=observe(origin)
        if state in LIVE:
            write(receipt,dict(utc=now(),status='waiting_shadow_job',shadow_GPU=origin,slurm_state=state))
            time.sleep(30)
            continue
        if (state,code)!=('COMPLETED','0:0'):
            write(receipt,dict(utc=now(),status='shadow_requires_inspection',shadow_GPU=origin,state=state,exit_code=code))
            return
        if not contract.is_file():
            p=checked()
            src=BASE/f'GPU_{origin}/completed.json'
            replay=read(src)
            assert replay['status']=='whole_archived_glass_trajectory_shadow_exact'
            assert replay['GPU_job']==origin and replay['plan_sha256']==p['identity_sha256']
            assert replay['actual_steps']==520 and replay['verified_corruptions']>=530
            assert replay['all_actions_equal'] and replay['original_termination_equal'] and not replay['new_scored_rollouts']
            write(contract,dict(utc=now(),status='qualified_exact_noise48_opt_in',severity=8,
                   vendor_sha256=sha(VENDOR),library=p['library'],library_sha256=sha(p['library']),
                   replay=str(src),replay_sha256=sha(src),renderer_sha256=sha(BASE/'accelerated_renderer.py'),
                   canonical_renderer_sha256=sha(ROOT/'alignment/v33/evaluate.py'),active_evaluators_changed=False))
        job=submit(['--nodelist=compute-node','--time-min=00:08:00',str(BASE/'TRANSPORT_GPU.sbatch')])
        write(receipt,dict(utc=now(),status='submitted' if job else 'waiting_for_slurm_slot',
                          shadow_GPU=origin,transport_GPU=job,qualification_sha256=sha(contract)))
        if job:
            print(job,flush=True)
            return
        time.sleep(30)


if __name__=='__main__':
    main()
