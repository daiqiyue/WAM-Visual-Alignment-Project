"""Screen effective-video and factor-video merges on identical clean windows."""

import hashlib
import os
from pathlib import Path
import random

import numpy as np
import torch

from v6.data import Windows
from v33.common import allocation, digest, now, sha, write
from v67_arps.utils import fingerprint
from v114_dino_spatial_relation.audit_adapter_drift import parameters, read
from v121_adapter_interpolation.screen import BASE as SOURCE, Runtime, check_alpha, checked as source_plan, install

from .merge import ALPHAS, VIDEO, build


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
KINDS = ('factor_video_control','effective_video_rank8')


def freeze():
    assert not PLAN.exists()
    source = source_plan()
    cpu = read(BASE/'CPU_completed.json')
    assert cpu['status'] == 'verified_exact_saved_5k_original_rank_video_merges'
    assert cpu['source_plan_sha256'] == sha(SOURCE/'plan.json')
    assert [x['alpha'] for x in cpu['points']] == list(ALPHAS)
    assert all(sha(BASE/name) == expected for name,expected in cpu['sources'].items())
    assert cpu['checkpoint_sha256'] == {k:v['checkpoint']['sha256'] for k,v in source['endpoints'].items()}
    p = dict(utc=now(), status='locked_clean_only', v121_plan_sha256=sha(SOURCE/'plan.json'),
             CPU_audit_sha256=sha(BASE/'CPU_completed.json'), endpoints=cpu['checkpoint_sha256'],
             alphas=list(ALPHAS), variants=list(KINDS), training_split='clean LIBERO-10 only',
             samples=142, episodes=71, max_relative_clean_FM=1.05,
             selection='Highest fixed alpha of effective rank8 method within clean threshold after replay; video-only factor variants diagnostic only.',
             inference_actor_trainables='Native 5k exact: all action LoRA and warm residual bridge tensors',
             Plus_outcomes_used=False, existing_model_update_count=0,
             sources={name:sha(BASE/name) for name in ('merge.py','audit_cpu.py','screen_gpu.py','SCREEN_GPU.sbatch')})
    p['identity_sha256'] = digest(p)
    write(PLAN,p)
    return p


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert sha(SOURCE/'plan.json') == p['v121_plan_sha256']
    assert sha(BASE/'CPU_completed.json') == p['CPU_audit_sha256']
    assert all(sha(BASE/name)==expected for name,expected in p['sources'].items())
    assert p['alphas'] == list(ALPHAS) and p['variants'] == list(KINDS)
    return p


def construct(native, spatial, kind, alpha):
    if kind == 'factor_video_control':
        return {name:torch.lerp(value,spatial[name],alpha) if name.startswith(VIDEO) else value
                for name,value in native.items()}
    assert kind == 'effective_video_rank8'
    weights, _ = build(native,spatial,alpha)
    return weights


def state_sha(weights):
    h = hashlib.sha256()
    for name,value in sorted(weights.items()):
        h.update(name.encode()+b'\0')
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    dev = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    job = os.environ['SLURM_JOB_ID']
    p, source = checked(), source_plan()
    torch.set_num_threads(1)
    native, x = parameters(source['endpoints']['native']['checkpoint'],5000)
    spatial, y = parameters(source['endpoints']['spatial']['checkpoint'],5000)
    assert x == y and x['split'] == 'train'
    # Create CPU FP64 QR/SVD factors once before loading the policy on the device.
    variants = {(kind,alpha):construct(native,spatial,kind,alpha) for kind in KINDS for alpha in ALPHAS}
    for weights in variants.values():
        assert all(torch.equal(weights[n],v) for n,v in native.items() if not n.startswith(VIDEO))
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    out = BASE/f'GPU_{job}'
    out.mkdir()
    rt = Runtime(out/'runtime','spatial',inference=True)
    assert fingerprint(rt.model) == source['initial_trainable_sha256'] and rt.teacher is None
    rt.model.eval().requires_grad_(False)
    valid = Windows('validation')
    orig = source['endpoints']['native']
    assert sha(orig['validation_path']) == orig['validation_sha256']
    saved = read(orig['validation_path'])['samples']
    assert len(saved)==p['samples'] and len({row['episode_index'] for row in saved})==p['episodes']
    points = []
    for kind,alpha in [('native',0), *variants]:
        weights = native if kind=='native' else variants[kind,alpha]
        install(rt,weights,weights,0)
        rows = check_alpha(rt,valid,source['indices'],saved)
        values = np.array([r['action_FM'] for r in rows])
        point = dict(variant=kind,alpha=alpha,mean_action_FM=float(values.mean()),
                     reproduced_native=(bool(np.allclose(values,[r['action_FM'] for r in saved],rtol=2e-3,atol=1e-5))
                                        if kind=='native' else None),
                     trainable_tensor_sha256=state_sha(weights),rows=rows)
        points.append(point)
        write(out/'progress.json',dict(utc=now(),points=points,plan_sha256=p['identity_sha256'],new_scored_rollouts=0))
        print(kind,alpha,point['mean_action_FM'],flush=True)
        if kind=='native':
            assert point['reproduced_native'], 'Native clean replay differs'
    ceiling = p['max_relative_clean_FM'] * points[0]['mean_action_FM']
    eligible = [r['alpha'] for r in points if r['variant']=='effective_video_rank8' and r['mean_action_FM']<=ceiling]
    write(out/'completed.json',dict(utc=now(),status='completed_video_only_clean_screen',GPU_job=job,
          node=dev['NodeList'],plan_sha256=p['identity_sha256'],selection_ceiling=ceiling,
          selected_alpha=max(eligible,default=None),new_optimizer_updates=0,new_scored_rollouts=0,
          policy_teacher_absent=True, points=points))


if __name__ == '__main__':
    main()
