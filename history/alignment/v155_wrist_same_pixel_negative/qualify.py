"""Keep the old same-index location as a negative when metric tracks cross tokens."""

from argparse import ArgumentParser
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from v33.common import ROOT, sha, write
from v154_wrist_metric_correspondence import qualify as original


BASE=Path(__file__).resolve().parent


def real_negative(anchor,historical,geometry):
    similarity,query,positive=original.predicted_scores(anchor,historical,geometry)
    index=torch.arange(original.GRID**2,device=anchor.device)[None]
    delta_rows=(index//original.GRID-positive[:,None]//original.GRID).square()
    delta_columns=(index%original.GRID-positive[:,None]%original.GRID).square()
    irrelevant_neighbours=(delta_rows+delta_columns<4)&(index!=positive[:,None])&(index!=query[:,None])
    logits=(similarity/.12).masked_fill(irrelevant_neighbours,-torch.inf)
    emphasis=anchor.new_tensor([2. if r['near_projected_close'] else 1. for r in geometry],dtype=torch.float32)
    terms=F.cross_entropy(logits,positive,reduction='none')
    return (terms*emphasis).sum()/emphasis.sum()


def checks():
    rng=torch.Generator().manual_seed(155)
    a,b=[torch.randn(1,784,8,generator=rng,requires_grad=True) for _ in range(2)]
    pair=[dict(current=52,prior=53,near_projected_close=False)]
    query=pair[0]['current']
    challenger=query//14*28+query%14+14
    # Move the same-pixel old feature toward cosine 1 while leaving the physical positive untouched.
    updated=b.detach().clone()
    updated[0,challenger]=a.detach()[0,challenger]
    old_before=original.metric_term(a,b,pair)
    old_after=original.metric_term(a,updated,pair)
    assert torch.equal(old_before,old_after)
    new_before=real_negative(a,b,pair)
    new_after=real_negative(a,updated,pair)
    assert new_after>new_before
    assert torch.isfinite(new_after)
    new_after.backward()
    original.slots(a.grad)
    assert b.grad is None
    return dict(strict_same_pixel_distractor_penalized=True, unrelated_neighbours_still_masked=True,
                earlier_memory_detached=True, direct_gradient_only_current_wrist=True)


def freeze():
    p=BASE/'qualification_lock.json'
    assert not p.exists()
    source=original.BASE/'verified.json'
    failure=json.loads(source.read_text())
    assert not failure['qualification_passed'] and failure['new_plus']==0
    files=(Path(__file__),BASE/'verify.py',BASE/'QUALIFY_GPU.sbatch',BASE/'VERIFY_CPU.sbatch',source,
           ROOT/'alignment/v154_wrist_metric_correspondence/qualify.py',
           ROOT/'alignment/v154_wrist_metric_correspondence/verify.py',
           ROOT/'alignment/v143_spatial_grasp_policy/GPU_ENV.sh')
    plan=dict(plan_sha256=sha(original.PLAN),tests=checks(),sources={str(f.relative_to(ROOT)):sha(f) for f in files},
              intervention='Retain the same-location wrong patch inside the negative set; all other neighbours handled identically.',
              selection='identical previous held pair and held sampled action criteria')
    write(p,plan)
    print(plan['tests'],flush=True)


def run():
    # The original runner verifies its sources and source data. Only the correspondence term and directory change.
    checks()
    with patch.multiple(original,BASE=BASE,metric_term=real_negative):
        original.run()


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--freeze',action='store_true')
    freeze() if cli.parse_args().freeze else run()
