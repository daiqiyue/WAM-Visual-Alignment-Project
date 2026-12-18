"""Reproduce the actual failure and verify all40 real CSA labels against independent KL."""
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from v33.common import ROOT, now, write
from v54.attention import KL
from .teacher import policy_target_shape

BASE=Path(__file__).resolve().parent


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized()
    with np.load(ROOT/'alignment/v62/results/maps.npz',allow_pickle=False) as arrays:
        maps=arrays['raw'].copy()
    assert maps.shape==(40,14,14)
    failures=0;values=[];gradients=[]
    for array in maps:
        target=torch.from_numpy(array).flatten()
        logp=F.log_softmax(torch.linspace(-2,2,196).repeat(4,1),dim=-1).requires_grad_()
        try:KL(logp,target)
        except AssertionError:failures+=1
        else:raise AssertionError('Original failure did not reproduce')
        repaired=policy_target_shape(target)
        assert repaired.shape==(1,196) and torch.equal(repaired.flatten(),target)
        ours=KL(logp,repaired)
        reference=F.kl_div(logp,repaired.expand_as(logp),reduction='batchmean')
        a=torch.autograd.grad(ours,logp,retain_graph=True)[0]
        b=torch.autograd.grad(reference,logp)[0]
        values.append(float((ours-reference).abs()))
        gradients.append(float((a-b).abs().max()))
        assert torch.allclose(ours,reference,atol=1e-6,rtol=1e-6)
        assert torch.equal(a,b)
    write(BASE/'contract_completed.json',dict(status='completed',utc=now(),
        CPU_job=os.environ['SLURM_JOB_ID'],actual_CSA_labels=40,old_shape_failures_reproduced=failures,
        repaired_values_bitwise_equal=True,max_KL_reference_abs_error=max(values),
        max_gradient_reference_abs_error=max(gradients),new_GPU_compute=0,
        new_policy_updates=0,new_rollouts=0))
    print('40real labels: oldshape fails, repaired probabilityvalues exact, referenceKL and gradients agree.')


if __name__=='__main__':main()
