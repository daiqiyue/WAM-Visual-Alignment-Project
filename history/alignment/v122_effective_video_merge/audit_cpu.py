"""Audit exact saved 5k video updates and the original-rank merge."""

import math
import os
from pathlib import Path

import torch

from v33.common import now, sha, write
from v114_dino_spatial_relation.audit_adapter_drift import parameters
from v121_adapter_interpolation.screen import BASE as SOURCE, checked as source_plan

from .merge import ALPHAS, build, compress, effective_interpolation


BASE = Path(__file__).resolve().parent


def synthetic_check():
    gen = torch.Generator().manual_seed(122)
    a0,b0,a1,b1 = [torch.randn(shape, generator=gen, dtype=torch.float64)
                   for shape in ((3,17),(21,3),(3,17),(21,3))]
    transform = torch.diag(torch.tensor([0.5,2.0,4.0],dtype=torch.float64))
    alpha = 0.25
    a,b = effective_interpolation(a0,b0,a1,b1,alpha)
    exact = (1-alpha)*(b0@a0) + alpha*(b1@a1)
    torch.testing.assert_close(b@a,exact,rtol=1e-12,atol=1e-12)
    c,d,discarded = compress(a,b,3)
    u,s,vh = torch.linalg.svd(exact,full_matrices=False)
    dense_solution = (u[:,:3] * s[:3]) @ vh[:3]
    torch.testing.assert_close(d@c,dense_solution,rtol=1e-12,atol=1e-12)
    assert math.isclose(float((exact-d@c).square().sum()),discarded,rel_tol=1e-12)
    a2,b2 = effective_interpolation(a0,b0,transform@a1,b1@torch.linalg.inv(transform),alpha)
    c2,d2,_ = compress(a2,b2,3)
    torch.testing.assert_close(d2@c2,d@c,rtol=1e-12,atol=1e-12)
    return dict(concatenation_matches_dense=True, truncated_solution_matches_dense=True,
                discarded_singular_energy_verified=True, equivalent_LoRA_basis_same_effective_merge=True)


def main():
    assert os.environ.get('SLURM_JOB_ID') and not torch.cuda.is_available()
    torch.set_num_threads(1)
    tests = synthetic_check()
    plan = source_plan()
    paths = plan['endpoints']
    native,native_coverage = parameters(paths['native']['checkpoint'],5000)
    spatial,spatial_coverage = parameters(paths['spatial']['checkpoint'],5000)
    assert native_coverage == spatial_coverage and native_coverage['split'] == 'train'
    measured = []
    for alpha in ALPHAS:
        wave, audit = build(native,spatial,alpha)
        assert len(wave) == 336 and all(torch.isfinite(x).all() for x in wave.values())
        print(alpha,audit,flush=True)
        measured.append(dict(alpha=alpha, **audit))
    path = BASE / 'CPU_completed.json'
    assert not path.exists()
    write(path,dict(utc=now(), status='verified_exact_saved_5k_original_rank_video_merges',
                    CPU_job=os.environ['SLURM_JOB_ID'],CPU_step=os.environ.get('SLURM_STEP_ID'),
                    source_plan_sha256=sha(SOURCE/'plan.json'),sources={f:sha(BASE/f) for f in ('merge.py','audit_cpu.py')},
                    checkpoint_sha256={k:v['checkpoint']['sha256'] for k,v in paths.items()},
                    clean_episodes=len(native_coverage['episodes']),clean_windows=len(native_coverage['windows']),
                    tests=tests,points=measured,new_optimizer_updates=0,new_rollouts=0))


if __name__ == '__main__':
    main()
