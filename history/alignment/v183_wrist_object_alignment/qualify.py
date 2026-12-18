"""Reproduce the query-free wrist readout and qualify its auxiliary gradient."""

from argparse import ArgumentParser
import os
from pathlib import Path
from statistics import median

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import read, slurm_done
from v179_dense_wrist_alignment.qualify import direct_wrist
from v182_joint_object_localization import probe as source


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'qualification_plan.json'
LOGIT_SCALE = 8.


def fit_wrist(states, features, tasks, episodes, density):
    fitted = {}
    for task in sorted(set(tasks)):
        keep = tasks == task
        x, feat, demos, y = states[keep], features[keep, 1], episodes[keep], density[keep, 1]
        weights = source.weight_by_episode(demos)
        fold = np.searchsorted(np.unique(demos), demos) % 5
        prior = source.ridge(x, y, weights, .1)
        baseline = np.empty_like(y)
        for i in range(5):
            valid = fold == i
            assert valid.any()
            fit = source.ridge(x[~valid], y[~valid], weights[~valid], .1)
            baseline[valid] = source.predict(x[valid], fit)
        tokens = source.visual_design(feat).reshape(len(x) * len(source.GRID), -1)
        residual = source.ridge(tokens, (y - baseline).reshape(-1, 1), np.repeat(weights, len(source.GRID)), .25)
        fitted[int(task)] = (prior, residual)
    return fitted


def scores(memory, proprio, projection, fitted):
    import torch
    from torch.nn import functional as F
    from v128_clean_motion_prior.retrieval import pose

    prior, (mean, std, bias, coefficients) = fitted
    geometry = source.predict(pose(proprio[None]), prior)[0]
    geometry = torch.as_tensor(geometry, device=memory.device, dtype=torch.float32)
    wrist = memory.reshape(2, 14, 2, 14, 2048)[0, :, 1].reshape(196, 2048).float()
    reduced = F.layer_norm(wrist, (2048,)) @ projection
    visual = F.normalize(reduced - reduced.mean(dim=0, keepdim=True), dim=-1)
    grid = torch.as_tensor(source.GRID - .5, device=memory.device, dtype=torch.float32)
    design = torch.cat((visual, visual * grid[:, :1], visual * grid[:, 1:]), dim=-1)
    mean, std, bias, coefficients = [torch.as_tensor(v, device=memory.device, dtype=torch.float32)
                                     for v in (mean, std, bias, coefficients)]
    return geometry + (bias + ((design - mean) / std) @ coefficients)[:, 0]


def auxiliary(memory, proprio, row, projection, fitted):
    import torch

    weight = source.label_density([row])[0, 1]
    target = torch.as_tensor(weight / weight.sum(), device=memory.device, dtype=torch.float32)
    logits = LOGIT_SCALE * scores(memory, proprio, projection, fitted)
    return -(target * logits.log_softmax(dim=0)).sum()


def tests():
    import torch

    rng = np.random.default_rng(183)
    p = np.zeros(8, dtype=np.float32)
    w = torch.tensor(rng.normal(size=(2048, 6)).astype(np.float32)) / np.sqrt(6.)
    memory = torch.tensor(rng.normal(size=(1, 784, 2048)).astype(np.float32), requires_grad=True)
    geom = (np.zeros(14), np.ones(14), np.zeros(196), np.zeros((14, 196)))
    residual = (np.zeros(18), np.ones(18), np.zeros(1), rng.normal(size=(18, 1)))
    row = dict(centers=[[[111., 95.], [15., 51.]], [[223., 133.], [96., 122.]]])
    loss = auxiliary(memory, p, row, w, (geom, residual))
    loss.backward()
    direct_wrist(memory.grad)
    assert loss.isfinite() and loss > 0
    alternative = dict(centers=[[[0., 0.], r[1]] for r in row['centers']])
    assert torch.equal(loss, auxiliary(memory, p, alternative, w, (geom, residual)))
    return True


def freeze():
    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES') and tests()
    lock = source.checked()
    receipt_path = source.BASE / 'verified.json'
    receipt = read(receipt_path)
    slurm_done(receipt['job'])
    original = source.BASE / f"GPU_{receipt['job']}" / 'predictions.npz'
    assert receipt['source_sha256'] == sha(original)
    wrist = receipt['metrics']['wrist']
    assert wrist['paired_episode_descriptive_interval_px'][1] < 0
    assert wrist['within_one_token']['pose_task_and_visual'] > wrist['within_one_token']['pose_task']
    assert wrist['within_one_token']['pose_task_and_visual'] > wrist['within_one_token']['misregistered_visual_control']
    samples = {}
    for r in read(lock['labels'])['rows']['train']:
        w = r['window']
        samples.setdefault(w['task_index'], w)
    assert sorted(samples) == lock['coverage']['train']['tasks']
    files = (Path(__file__), BASE / 'audit.py', BASE / 'QUALIFY_GPU.sbatch', source.PLAN,
             Path(lock['labels']), original, receipt_path)
    plan = dict(utc=now(), clean_source=lock['labels'], archive=str(original), gradient_windows=list(samples.values()),
                original_clean_only=True, originals={str(p): sha(p) for p in files}, logit_scale=LOGIT_SCALE,
                scope='only qualify the wrist auxiliary on actual native features; zero policy updates')
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert plan['original_clean_only'] and plan['logit_scale'] == LOGIT_SCALE
    assert all(sha(p) == v for p, v in plan['originals'].items())
    return plan


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v124_future_noise_medoid.screen import checked as base_plan, restore
    from v168_clean_object_motion_alignment.qualify import actor

    node = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan = checked()
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'GPU_{job}'
    out.mkdir()
    runtime = restore(out / 'runtime', base_plan())
    runtime.model.eval()
    before = fingerprint(runtime.model)
    projection = torch.randn((2048, source.FEATURE_WIDTH), generator=torch.Generator().manual_seed(source.PROJECTION_SEED)).cuda() / source.FEATURE_WIDTH ** .5
    rows = read(plan['clean_source'])['rows']
    train = [r['window'] for r in rows['train']]
    validation = [r['window'] for r in rows['validation']]
    train_data = Windows('train')
    x, f = source.extract(runtime, train_data, train, projection)
    q, g = source.extract(runtime, Windows('validation'), validation, projection)
    train_tasks = np.asarray([w['task_index'] for w in train])
    val_tasks = np.asarray([w['task_index'] for w in validation])
    fitted = fit_wrist(x, f, train_tasks, np.asarray([w['episode_index'] for w in train]), source.label_density(rows['train']))
    recovered = np.empty((len(validation), len(source.GRID)))
    for task, (prior, residual) in fitted.items():
        selected = val_tasks == task
        tokens = source.visual_design(g[selected, 1]).reshape(selected.sum() * 196, -1)
        recovered[selected] = source.predict(q[selected], prior) + source.predict(tokens, residual).reshape(selected.sum(), 196)
    with np.load(plan['archive'], allow_pickle=False) as baseline:
        error = float(np.max(np.abs(recovered - baseline['pose_task_and_visual'][:, 1])))
    assert error <= 1e-10

    runtime.train_mode()
    gradients = []
    for i, window in enumerate(plan['gradient_windows']):
        row = next(r for r in rows['train'] if r['window'] == window)
        item = train_data.at(window)
        action, memory = actor(runtime, item, 183000 + i)
        loss = auxiliary(memory, item['current'].proprio, row, projection, fitted[window['task_index']])
        a, = torch.autograd.grad(action, memory, retain_graph=True)
        params = [p for p in runtime.e.transformer.parameters() if p.requires_grad]
        region, *hidden = torch.autograd.grad(loss, [memory, *params], allow_unused=True)
        direct_wrist(region)
        norm = sum(float(v.float().square().sum()) for v in hidden if v is not None) ** .5
        ratio = float(a.float().norm() / region.float().norm())
        assert np.isfinite([norm, ratio]).all() and norm > 0 and ratio > 0
        gradients.append(dict(window=window, loss=float(loss.detach()), video_lora_norm=norm,
                              action_to_aux_ratio=ratio, current_wrist_direct=True))
    assert before == fingerprint(runtime.model) and runtime.teacher is None
    model = out / 'wrist_readout.npz'
    params = {f'{task}_{name}_{i}': v for task, pair in fitted.items()
              for name, weights in zip(('prior', 'residual'), pair, strict=True) for i, v in enumerate(weights)}
    np.savez_compressed(model, **params)
    write(out / 'completed.json', dict(utc=now(), job=job, node=node['NodeList'], plan=plan['identity_sha256'],
          heldout_max_abs_reproduction_error=error, heldout_windows=len(validation), gradients=gradients,
          readout_sha256=sha(model), calibration=.15 * median(g['action_to_aux_ratio'] for g in gradients),
          weights_unchanged=True, policy_updates=0, new_rollouts=0))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--freeze', action='store_true')
    args = cli.parse_args()
    freeze() if args.freeze else run()
