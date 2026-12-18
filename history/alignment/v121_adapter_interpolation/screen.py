"""Select a common-initialization adapter interpolation on clean validation only."""
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from v6.data import Windows
from v33.common import allocation, digest, now, sha, write
from v67_arps.utils import fingerprint
from v114_dino_spatial_relation.audit_adapter_drift import parameters
from v114_dino_spatial_relation.runtime import Runtime


BASE = Path(__file__).resolve().parent


def checked():
    path = BASE/'plan.json'
    p = json.loads(path.read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(Path(name))==expected for name,expected in p['sources'].items())
    return p


@torch.no_grad()
def install(runtime, reference, aligned, alpha):
    """Interpolate stored tensors, preserving both endpoints exactly."""
    assert 0<=alpha<=1
    target = dict(runtime.model.named_parameters())
    assert set(reference)==set(aligned) and set(reference)<=set(target)
    for name, x in reference.items():
        y = aligned[name]
        assert target[name].shape==x.shape==y.shape and target[name].dtype==x.dtype==y.dtype==torch.float32
        value = x if alpha==0 else y if alpha==1 else torch.lerp(x,y,alpha)
        target[name].copy_(value)


@torch.no_grad()
def check_alpha(runtime, validation, indices, fingerprints):
    rows = []
    for index,row in zip(indices,fingerprints,strict=True):
        item = validation.get(index)
        assert item['split']=='validation' and item['key']==row['sample'] and item['episode_index']==row['episode_index']
        features, info = runtime.action_conditioning_pass(item['current'],900+index)
        assert not info['GT_future_in_condition']
        torch.manual_seed(900+index)
        torch.cuda.manual_seed_all(900+index)
        error = float(runtime.action_loss(runtime.memories(features,item['current']),item))
        assert np.isfinite(error)
        rows.append(dict(index=index,sample=item['key'],episode_index=item['episode_index'],action_FM=error))
    return rows


def main():
    resources = allocation()
    job = os.environ['SLURM_JOB_ID']
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    ref, ref_cover = parameters(p['endpoints']['native']['checkpoint'],5000)
    alt, alt_cover = parameters(p['endpoints']['spatial']['checkpoint'],5000)
    assert ref_cover==alt_cover and ref_cover['split']=='train'
    measured = {}
    for kind,e in p['endpoints'].items():
        f = Path(e['validation_path'])
        assert sha(f)==e['validation_sha256']
        measured[kind] = json.loads(f.read_text())['samples']
    def ids(rows): return [(r['index'],r['sample'],r['episode_index']) for r in rows]
    assert ids(measured['native'])==ids(measured['spatial'])
    assert [r['index'] for r in measured['native']]==p['indices']
    out = BASE/f'GPU_{job}'
    out.mkdir()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    runtime = Runtime(out/'runtime','spatial',inference=True)
    assert fingerprint(runtime.model)==p['initial_trainable_sha256'] and runtime.teacher is None
    runtime.model.eval().requires_grad_(False)
    valid = Windows('validation')
    results = []
    for alpha in p['alphas']:
        install(runtime,ref,alt,alpha)
        rows = check_alpha(runtime,valid,p['indices'],measured['native'])
        average = sum(x['action_FM'] for x in rows)/len(rows)
        point = dict(alpha=alpha,mean_action_FM=average,rows=rows)
        if alpha in (0,1):
            key = 'native' if alpha==0 else 'spatial'
            replay = [r['action_FM'] for r in rows]
            prior = [r['action_FM'] for r in measured[key]]
            point.update(endpoint_max_absolute_error=float(np.max(np.abs(np.array(replay)-prior))),
                         endpoint_reproduced=bool(np.allclose(replay,prior,rtol=2e-3,atol=1e-5)))
        results.append(point)
        write(out/'progress.json',dict(utc=now(),points=results,new_optimizer_updates=0,new_scored_rollouts=0))
        print('CLEAN_INTERPOLATION_ALPHA',alpha,average,flush=True)
    endpoints_ok = all(r['endpoint_reproduced'] for r in results if r['alpha'] in (0,1))
    native = next(r['mean_action_FM'] for r in results if r['alpha']==0)
    eligible = [r for r in results if r['mean_action_FM'] <= p['max_relative_clean_FM']*native]
    chosen = max(r['alpha'] for r in eligible) if endpoints_ok else None
    write(out/'completed.json',dict(utc=now(),status='completed_clean_only_adapter_interpolation',GPU_job=job,
          node=resources['NodeList'],plan_sha256=p['identity_sha256'],endpoints_reproduced=endpoints_ok,
          selected_alpha=chosen,selection_new_candidate=chosen is not None and 0<chosen<1,
          points=results,new_scored_rollouts=0,new_optimizer_updates=0,policy_teacher_absent=True,
          scope='Linear interpolation of stored FP32 factors and trainable residual tensors. This is not linear interpolation of their effective BA products.'))


if __name__=='__main__':
    main()
