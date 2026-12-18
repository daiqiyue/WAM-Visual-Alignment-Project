"""Use released C0 and real clean demonstrations to qualify the new loss."""
import io
import json
import os
from pathlib import Path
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
from v107_action_key_main.common import BASE as NATIVE, assert_training_allowed

from .runtime import BASE, Runtime, train_step


def main():
    resources = allocation()
    assert_training_allowed()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    cpu_job = os.environ['AFFINITY_CPU_JOB']
    cpu = json.loads((BASE / f'CPU_{cpu_job}.json').read_text())
    assert cpu['status'] == 'spatial_affinity_objective_CPU_verified' and cpu['tests'] == 7
    assert all(sha(BASE / name) == value for name, value in cpu['sources'].items())
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'GPU_{job}'
    out.mkdir()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    rt = Runtime(out / 'runtime', 'spatial')
    native = json.loads((NATIVE / 'none_completed.json').read_text())
    assert sha(native['result']) == native['sha256']
    expected = json.loads(Path(native['result']).read_text())['common_initial_trainables_sha256']
    assert fingerprint(rt.model) == expected

    data = Windows('train')
    item = data.get(0)
    assert item['split'] == 'train' and bool(item['future_valid'].all())
    targets = rt.teacher.targets(item, data)
    assert all(not param.requires_grad for param in rt.teacher.model.parameters())
    assert targets[0].shape == (1, 784, 768) and targets[1].all()

    rt.train_mode()
    features, mapping = rt.action_conditioning_pass(item['current'], 100000)
    assert not mapping['GT_future_in_condition'] and mapping['latent_rgb_groups'] == [[0], [2, 4, 6, 8]]
    assert features[17].shape == (1, 784, 2048)
    memories = rt.memories(features, item['current'])
    assert len(memories) == 8 and all(value.shape == features[17].shape for value in memories)
    action = rt.action_loss(memories, item)
    auxiliary = rt.auxiliary(features, targets)
    action_gradient, = torch.autograd.grad(action, features[17], retain_graph=True)
    spatial_gradient, = torch.autograd.grad(auxiliary, features[17], retain_graph=True)
    video_lora = [p for p in rt.e.transformer.parameters() if p.requires_grad]
    gradients = torch.autograd.grad(auxiliary, video_lora, allow_unused=True)
    action_norm, spatial_norm = (float(g.float().norm()) for g in (action_gradient, spatial_gradient))
    video_norm = sum(float(g.float().square().sum()) for g in gradients if g is not None)**.5
    assert all(np.isfinite(value) and value > 0 for value in (action_norm, spatial_norm, video_norm))
    weight = .1 * action_norm / spatial_norm
    before = dict(action_FM=float(action.detach()), spatial_MSE=float(auxiliary.detach()))
    del features, memories, action, auxiliary, targets, gradients, action_gradient, spatial_gradient

    opt = optimizer(rt)
    first = train_step(rt, data, 0, opt, weight)
    names = ('objective.py', 'runtime.py', 'rng_isolation.py', 'test_cpu.py', 'qualify_gpu.py', 'QUALIFY_GPU.sbatch')
    config = dict(sources={str((BASE / name).relative_to(ROOT)): sha(BASE / name) for name in names},
                  scope='two clean windows; transient qualification only', inference_teacher=False)
    config['identity_sha256'] = digest(config)
    buffer = io.BytesIO()
    torch.save(payload(rt, opt, 1, data.coverage_report(), config), buffer)
    second = train_step(rt, data, 1, opt, weight)
    saved = state(rt, opt)
    buffer.seek(0)
    load(buffer, rt, config, opt)
    replay = train_step(rt, data, 1, opt, weight)
    assert second == replay and same_values(saved, state(rt, opt))
    actions = rt.predict_action(item['current'], 7)
    assert rt.model.action_model.routing_trace == list(range(8)) * 4
    del rt.teacher
    rt.teacher = None
    after = rt.predict_action(item['current'], 7)
    assert actions.shape == (8, 7) and np.isfinite(after).all() and np.array_equal(actions, after)
    write(out / 'completed.json', dict(utc=now(), status='native_H17_DINOv2_spatial_full_C0_GPU_verified',
          GPU_job=job, hardware=resources, sources=config['sources'], seed=0, matching_native_initialization_sha256=expected,
          pre_update=before, action_to_H17_grad=action_norm, spatial_to_H17_grad=spatial_norm,
          spatial_to_video_LoRA_grad=video_norm, qualification_loss_weight=weight,
          first_step=first, reproducible_second_step=second, exact_next_step_parameters_optimizer_rng=True,
          original_H17_action_memory_tokens=784, actual_eight_readers_per_sampling_step=True,
          teacher_removal_actions_exact=True, true_future_in_actor_input=False,
          transient_optimizer_updates=3, retained_optimizer_updates=0, production_checkpoints=0,
          online_teacher=False, new_rollouts=0))


if __name__ == '__main__':
    main()
