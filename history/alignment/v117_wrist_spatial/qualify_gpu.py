"""Check actual H17 routing, shared video gradients and restore on clean C0."""
import io
import os
import random

import numpy as np
import torch

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v84_head_fit.checkpoint import load, payload
from v98_native_relation_qualification.qualify import state
from v98_native_relation_qualification.runtime import optimizer
from v107_action_key_main.common import assert_training_allowed, plan
from v114_dino_spatial_relation.objective import camera_time_groups
from v114_dino_spatial_relation.train import train_step

from .runtime import BASE, Runtime
from expanded_plus.protocol import read


def checkpoint_sources(local):
    return {str((BASE / name).relative_to(ROOT)): value for name, value in local.items()}


def main():
    resources = allocation()
    assert_training_allowed()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    cpu_job = os.environ['WRIST_CPU_JOB']
    cpu = read(BASE / f'CPU_{cpu_job}.json')
    assert cpu['status'] == 'wrist_spatial_scope_verified' and cpu['tests'] == 5
    assert all(sha(BASE / name) == value for name, value in cpu['sources'].items())
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'GPU_{job}'
    out.mkdir()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    rt = Runtime(out / 'runtime')
    locked = plan()
    c0 = locked['common_initial_trainables_sha256']
    assert fingerprint(rt.model) == c0
    data = Windows('train')
    item = data.get(0)
    assert item['split'] == 'train' and bool(item['future_valid'].all())
    teacher, valid = rt.teacher.targets(item, data)
    assert teacher.shape == (1, 784, 768) and valid.all()
    assert all(not param.requires_grad for param in rt.teacher.model.parameters())

    rt.train_mode()
    features, mapping = rt.action_conditioning_pass(item['current'], 100000)
    assert not mapping['GT_future_in_condition'] and mapping['latent_rgb_groups'] == [[0], [2, 4, 6, 8]]
    memories = rt.memories(features, item['current'])
    h17 = features[17]
    assert h17.shape == (1, 784, 2048) and len(memories) == 8 and all(x.shape == h17.shape for x in memories)
    action = rt.action_loss(memories, item)
    aux = rt.auxiliary(features, (teacher, valid))
    action_grad, = torch.autograd.grad(action, h17, retain_graph=True)
    direct, = torch.autograd.grad(aux, h17, retain_graph=True)
    grouped = camera_time_groups(direct)
    assert not torch.count_nonzero(grouped[:, :, 0])
    wrist_norms = grouped[:, :, 1].float().flatten(2).norm(dim=-1)
    assert (wrist_norms > 0).all()
    gradients = torch.autograd.grad(aux, [param for param in rt.e.transformer.parameters() if param.requires_grad],
                                    allow_unused=True)
    video_norm = sum(float(g.float().square().sum()) for g in gradients if g is not None)**.5
    action_norm, direct_norm = (float(g.float().norm()) for g in (action_grad, direct))
    assert min(video_norm, action_norm, direct_norm) > 0
    weight = .1 * action_norm / direct_norm
    evidence = dict(aux_loss=float(aux.detach()), action_loss=float(action.detach()), action_H17_grad=action_norm,
                    wrist_H17_grad_by_time=wrist_norms.flatten().tolist(), external_H17_aux_grad=0,
                    shared_video_LoRA_aux_grad=video_norm, probe_weight=weight)
    del teacher, valid, features, memories, h17, aux, action, action_grad, direct, grouped, gradients

    opt = optimizer(rt)
    first = train_step(rt, data, 0, opt, weight)
    config = dict(sources=checkpoint_sources(cpu['sources']), scope='wrist-only transient updates on clean; not a production checkpoint')
    config['identity_sha256'] = digest(config)
    snapshot = io.BytesIO()
    torch.save(payload(rt, opt, 1, data.coverage_report(), config), snapshot)
    second = train_step(rt, data, 1, opt, weight)
    expected = state(rt, opt)
    snapshot.seek(0)
    load(snapshot, rt, config, opt)
    assert second == train_step(rt, data, 1, opt, weight) and same_values(expected, state(rt, opt))
    before = rt.predict_action(item['current'], 7)
    assert rt.model.action_model.routing_trace == list(range(8)) * 4
    rt.teacher = None
    after = rt.predict_action(item['current'], 7)
    assert before.shape == (8, 7) and np.isfinite(after).all() and np.array_equal(before, after)
    write(out / 'completed.json', dict(utc=now(), status='actual_C0_wrist_only_training_path_verified', GPU_job=job,
          CPU_job=cpu_job, node=resources['NodeList'], initial_parameters_sha256=c0, verified_sources=cpu['sources'],
          gradient_evidence=evidence, first=first, second=second, exact_optimizer_and_RNG_replay=True,
          inference_teacher_removal_exact=True, action_memory_tokens=784, online_teacher=False,
          transient_train_step_calls=3, retained_optimizer_updates=0, new_policy_rollouts=0))


if __name__ == '__main__':
    main()
