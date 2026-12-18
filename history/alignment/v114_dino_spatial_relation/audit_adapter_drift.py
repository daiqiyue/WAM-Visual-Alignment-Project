"""Measure actual low-rank adapter differences at the matched clean 5k checkpoints."""
from collections import defaultdict
from pathlib import Path
import json
import math
import os
import re

import torch

from v33.common import now, sha, write
from v92_checkpoint_io.checkpoint import decompress, stream_sha


BASE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


def parameters(receipt, step):
    path = Path(receipt['path'])
    assert path.stat().st_size==receipt['bytes'] and sha(path)==receipt['sha256']
    with path.open('rb') as stream:
        raw = decompress(stream)
    assert raw.getbuffer().nbytes==receipt['uncompressed_bytes']
    assert stream_sha(raw)==receipt['uncompressed_sha256']
    state = torch.load(raw,map_location='cpu',weights_only=False)
    assert state['step']==step and state['exact_training_resume_available']
    tensors = state['parameters']
    assert len(tensors)==336 and all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in tensors.values())
    return tensors,state['coverage']


def product_inner(a,b,c,d):
    """Return <BA, DC> without expanding the dense weight."""
    return float(((b.T @ d)*(a @ c.T)).sum())


def contribution(a,b,c,d):
    a,b,c,d = [x.double() for x in (a,b,c,d)]
    assert a.shape==c.shape and b.shape==d.shape and a.shape[0]==b.shape[1]
    original = product_inner(a,b,a,b)
    aligned = product_inner(c,d,c,d)
    inner = product_inner(a,b,c,d)
    diff = original+aligned-2*inner
    assert diff >= -1e-12
    return dict(baseline_squared=original,aligned_squared=aligned,difference_squared=max(0.,diff),inner=inner)


def group(name):
    if name.startswith('backbone_interface.extractor.transformer.'):
        block = int(re.search(r'transformer_blocks\.(\d+)',name)[1])
        return 'video_0_to_17' if block<=17 else 'video_after_17'
    assert name.startswith(('action_model.native.','action_model.model.')),name
    return 'action_DiT'


def summarize(rows):
    baseline = sum(r['baseline_squared'] for r in rows)
    aligned = sum(r['aligned_squared'] for r in rows)
    difference = sum(r['difference_squared'] for r in rows)
    inner = sum(r['inner'] for r in rows)
    assert baseline>0 and aligned>0
    return dict(count=len(rows),baseline_norm=math.sqrt(baseline),aligned_norm=math.sqrt(aligned),
                difference_norm=math.sqrt(difference),difference_over_baseline=math.sqrt(difference/baseline),
                cosine=inner/math.sqrt(baseline*aligned))


def main():
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(90)
    a,b,c,d = [torch.randn(*s,generator=g,dtype=torch.float64) for s in ((3,7),(9,3),(3,7),(9,3))]
    assert math.isclose(product_inner(a,b,c,d),float(((b@a)*(d@c)).sum()),rel_tol=1e-12,abs_tol=1e-12)
    reference = read(BASE/'production_plan.json')
    assert sha(reference['baseline_result'])==reference['baseline_result_sha256']
    baseline_fit = read(reference['baseline_result'])
    assert baseline_fit['common_initial_trainables_sha256']==reference['initial_parameters_sha256']
    old = next(r['receipt'] for r in baseline_fit['checkpoints'] if r['step']==5000 and r['role']=='milestone')
    current_receipt = BASE/'RUN_7186688/milestone_05000_receipt.json'
    current = read(current_receipt)
    assert current['parameters_optimizer_RNG_exact'] and current['step']==5000
    x,x_cover = parameters(old,5000)
    y,y_cover = parameters(current['receipt'],5000)
    assert set(x)==set(y) and x_cover['split']==y_cover['split']=='train'
    assert set(x_cover['windows'])==set(y_cover['windows']) and set(x_cover['episodes'])==set(y_cover['episodes'])
    modules, dense, categories = [], [], defaultdict(list)
    supported = set()
    for name in sorted(x):
        if not name.endswith('.lora_A'):
            continue
        prefix = name.removesuffix('.lora_A')
        pair = prefix+'.lora_B'
        kind = group(prefix)
        row = dict(name=prefix,group=kind,**contribution(x[name],x[pair],y[name],y[pair]))
        categories[kind].append(row)
        modules.append(row)
        supported.update((name,pair))
    for name in sorted(x.keys()-supported):
        assert 'lora_' not in name
        a,b = x[name].double(),y[name].double()
        assert a.shape==b.shape
        dense.append(dict(name=name,baseline_squared=float(a.square().sum()),aligned_squared=float(b.square().sum()),
                          difference_squared=float((a-b).square().sum()),inner=float((a*b).sum())))
    diagnostic = {label:summarize(values) for label,values in categories.items()}
    diagnostic['dense_non_LoRA_trainables'] = summarize(dense)
    result = dict(utc=now(),status='measured_matched_5000_checkpoint_adapter_drift', CPU_job=os.environ['SLURM_JOB_ID'],
                  CPU_step=os.environ.get('SLURM_STEP_ID'),clean_episodes=len(x_cover['episodes']),
                  clean_windows=len(x_cover['windows']),baseline_checkpoint_sha256=old['sha256'],
                  spatial_checkpoint_sha256=current['receipt']['sha256'],modules=modules,dense_modules=dense,
                  groups=diagnostic,optimizer_updates=0,new_rollouts=0,
                  scope='Exact stored FP32 factors, unscaled effective BA products in FP64. Relative divergences do not establish action mediation or OOD benefit.')
    write(BASE/'adapter_drift_5000.json',result)
    print(json.dumps(diagnostic,indent=2),flush=True)


if __name__=='__main__':
    main()
