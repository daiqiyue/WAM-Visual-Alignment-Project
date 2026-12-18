"""Validate clean teacher weighting with the full C0 policy on assigned GPU."""
import io
import os
import random
from statistics import median

import numpy as np
import torch

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v84_head_fit.checkpoint import load, payload
from v98_native_relation_qualification.qualify import state
from v98_native_relation_qualification.runtime import optimizer
from v107_action_key_main.common import assert_training_allowed, plan as native_plan
from v114_dino_spatial_relation.objective import camera_time_groups
from v114_dino_spatial_relation.train import train_step
from v117_wrist_spatial.objective import wrist_affinity_loss

from .runtime import BASE, Runtime
from expanded_plus.protocol import read


def gradient_summary(action, objective, h17):
    direct, = torch.autograd.grad(objective, h17, retain_graph=True)
    grouped = camera_time_groups(direct)
    assert not torch.count_nonzero(grouped[:, :, 0])
    wrist = grouped[:, :, 1].float().flatten(2).norm(dim=-1)
    assert (wrist > 0).all()
    da, db = action.float().flatten(), direct.float().flatten()
    return dict(loss=float(objective.detach()), wrist_grad=wrist[0].tolist(), external_grad=0,
                action_to_aux_norm_ratio=float(da.norm()/db.norm()),
                cosine_to_action=float(torch.nn.functional.cosine_similarity(da[None], db[None], eps=1e-12)))


def main():
    resources = allocation()
    assert_training_allowed()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert float(torch.ones(32,device='cuda').sum()) == 32
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    lock = read(BASE/'qualification_plan.json')
    assert lock['identity_sha256'] == digest({k: v for k, v in lock.items() if k != 'identity_sha256'})
    assert all(sha(ROOT/name) == value for name,value in lock['sources'].items())
    job = os.environ['SLURM_JOB_ID']
    out = BASE/f'GPU_{job}'
    out.mkdir()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    rt = Runtime(out/'runtime')
    native = native_plan()
    assert fingerprint(rt.model) == native['common_initial_trainables_sha256']
    assert all(not p.requires_grad for p in rt.teacher.model.parameters())
    data = Windows('train')
    rows = []
    for index in lock['clean_calibration_indices']:
        item = data.get(index)
        assert item['split'] == 'train' and bool(item['future_valid'].all())
        teacher, valid = rt.teacher.targets(item, data)
        assert teacher.shape == (1, 784, 768) and valid.all()
        rt.train_mode()
        features, mapping = rt.action_conditioning_pass(item['current'], 100000+index)
        assert not mapping['GT_future_in_condition'] and mapping['latent_rgb_groups'] == [[0], [2, 4, 6, 8]]
        h17 = features[17]
        memories = rt.memories(features, item['current'])
        assert h17.shape == (1, 784, 2048) and len(memories) == 8
        torch.manual_seed(500000+index)
        torch.cuda.manual_seed_all(500000+index)
        action = rt.action_loss(memories, item)
        action_grad, = torch.autograd.grad(action, h17, retain_graph=True)
        weighted = rt.auxiliary(features, (teacher, valid))
        uniform = wrist_affinity_loss(h17, teacher, valid)
        assert torch.isfinite(weighted) and torch.isfinite(uniform)
        rows.append(dict(index=index, sample=item['key'], uniform=gradient_summary(action_grad, uniform, h17),
                         change_weighted=gradient_summary(action_grad, weighted, h17)))
        del features, memories, h17, teacher, valid, action, action_grad, uniform, weighted
    assert any(row['uniform']['loss'] != row['change_weighted']['loss'] for row in rows)
    weight = 0.1 * median(row['change_weighted']['action_to_aux_norm_ratio'] for row in rows)
    opt = optimizer(rt)
    first = train_step(rt, data, 0, opt, weight, diagnostic=True)
    assert first['diagnostics']['auxiliary_to_video_LoRA'] > 0
    snapshot = io.BytesIO()
    torch.save(payload(rt, opt, 1, data.coverage_report(), lock), snapshot)
    second = train_step(rt, data, 1, opt, weight)
    expected = state(rt, opt)
    snapshot.seek(0)
    load(snapshot, rt, lock, opt)
    assert second == train_step(rt, data, 1, opt, weight) and same_values(expected, state(rt, opt))
    clean = data.get(0)['current']
    before = rt.predict_action(clean, 7)
    assert rt.model.action_model.routing_trace == list(range(8))*4
    rt.teacher = None
    assert np.array_equal(before, rt.predict_action(clean, 7)) and np.isfinite(before).all() and before.shape == (8, 7)
    write(out/'completed.json',dict(utc=now(),status='qualified_actual_C0_wrist_change',GPU_job=job,node=resources['NodeList'],
          qualification_sha256=lock['identity_sha256'],C0=native['common_initial_trainables_sha256'],
          clean_window_measurements=rows,calibrated_weight_for_transient_updates=weight,first=first,second=second,
          optimizer_RNG_next_update_exact=True,teacher_removal_actions_exact=True,online_teacher=False,
          retained_updates=0,temporary_step_calls=3,new_policy_rollouts=0))


if __name__ == '__main__':
    main()
