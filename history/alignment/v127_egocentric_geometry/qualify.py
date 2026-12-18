"""Use clean robot motion as an auxiliary target on the native wrist memory."""

from argparse import ArgumentParser
import io
import json
import math
import os
from pathlib import Path
import random
from statistics import mean, median
import subprocess

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v84_head_fit.checkpoint import cpu_copy, load as load_raw, payload
from v92_checkpoint_io.checkpoint import load
from v98_native_relation_qualification.qualify import state
from v98_native_relation_qualification.runtime import Runtime, optimizer
from v100_native_relation_evaluation.inference import pinned_model
from v107_action_key_main.common import assert_training_allowed
from v124_future_noise_medoid.consensus import normalized_actions

from .clean_geometry import BASE, OUT as LABELS, START, targets


PLAN = BASE / 'plan.json'
STEPS = 48
ARMS = ('readout_control', 'aligned_wrist')


def read(path):
    return json.loads(Path(path).read_text())


def wrist_delta(memory):
    b, tokens, channels = memory.shape
    assert tokens == 784
    wrist = memory.reshape(b, 2, 14, 28, channels)[:, :, :, 14:, :].float()
    spatial = F.layer_norm(wrist, (channels,)).reshape(b, 2, 2, 7, 2, 7, channels).mean(dim=(3, 5))
    return (spatial[:, 1] - spatial[:, 0]).reshape(b, 4 * channels)


def regression(head, memory, label, valid):
    prediction = head(wrist_delta(memory)).reshape(-1, 4, 3)
    # Number of valid scalar coordinates, including terminal masks.
    squared = (prediction - label).square()
    return squared.masked_fill(~valid[..., None], 0.).sum() / (valid.sum() * 3).clamp_min(1)


def self_test():
    generator = torch.Generator().manual_seed(127)
    x = torch.randn(2, 784, 16, generator=generator).requires_grad_(True)
    y = torch.zeros(2, 4, 3)
    valid = torch.tensor([[True, True, False, False], [False] * 4])
    with torch.random.fork_rng():
        torch.manual_seed(127)
        head = nn.Linear(64, 12)
    held = y.clone()
    held[~valid] = 600.
    value = regression(head, x, y, valid)
    assert torch.equal(value, regression(head, x, held, valid))
    gradient, = torch.autograd.grad(value, x)
    g = gradient.reshape(2, 2, 14, 28, 16)
    assert not bool(g[:, :, :, :14].any()) and not bool(g[1].any())
    assert all(bool(g[0, t, :, 14:].any()) for t in (0, 1))
    return dict(external_and_invalid_sample_gradient_zero=True, current_and_future_wrist_gradient=True,
                invalid_horizon_target_irrelevant=True)


def freeze():
    assert not PLAN.exists()
    source = read(LABELS)
    assert source['status'] == 'verified_clean_geometry_targets' and source['clean_only']
    assert not source['Plus_data_read'] and source['train_episodes'] == 308 and source['validation_episodes'] == 71
    (log,) = BASE.glob(f"clean-targets-{source['cpu_job']}.*.log")
    handle = log.stem.removeprefix('clean-targets-')
    accounting = subprocess.check_output(['sacct', '-j', source['cpu_job'], '-n', '-P',
                                         '-o', 'JobID,State,ExitCode'], text=True).splitlines()
    assert f'{handle}|COMPLETED|0:0' in accounting
    _, checkpoint = pinned_model('none')
    assert checkpoint['step'] == START
    common = read(ROOT / 'alignment/v126_future_noise_consistency/plan.json')
    paths = (Path(__file__), Path(__file__).with_name('clean_geometry.py'), BASE / 'QUALIFY_GPU.sbatch', LABELS,
             ROOT / 'dataset_split_v3.json', ROOT / 'alignment/src/runtime.py', ROOT / 'alignment/v126_future_noise_consistency/plan.json')
    p = dict(utc=now(), arms=list(ARMS), source_checkpoint_sha256=checkpoint['sha256'], cpu_target_job_step=handle,
             train_indices=list(range(START, START + STEPS)), clean_validation_indices=common['validation_indices'],
             weight_calibration_indices=list(range(START + 100, START + 108)), weight_calibration_H17_grad_ratio=.2,
             target_scales=source['normalization_RMS_train_only'], qualification_update_count=STEPS,
             current_only_policy_input=True, head_and_targets_at_inference=False, Plus_inputs_or_model_selection=False,
             sources={str(path): sha(path) for path in paths}, tests=self_test())
    assert len(p['clean_validation_indices']) == 20
    p['identity_sha256'] = digest(p)
    write(PLAN, p)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == h for path, h in p['sources'].items()) and p['tests'] == self_test()
    return p


def geometry(data, item, scales):
    table, _ = data.episode(item['episode_index'])
    frames = np.stack(table['observation.state']).astype(np.float64)
    frame = item['current_index']
    assert data.split == item['split'] and np.array_equal(frames[frame], item['current'].proprio)
    local, valid = targets(frames, frame)
    assert np.array_equal(valid, item['future_valid'])
    value = torch.as_tensor(local, device=scales.device)[None] / scales
    return value, torch.as_tensor(valid, device=scales.device)[None]


def forward(rt, item, i):
    f, meta = rt.action_conditioning_pass(item['current'], 100000 + i)
    assert not meta['GT_future_in_condition'] and f[17].shape == (1, 784, 2048)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(500000 + i)
        torch.cuda.manual_seed_all(500000 + i)
        action = rt.action_loss(rt.memories(f, item['current']), item)
    assert rt.model.action_model.routing_trace == list(range(8)) and rt.model.action_model._memories is None
    return action, f[17]


def calibrate(rt, head, data, p, scales):
    rt.train_mode()
    norms = []
    for index in p['weight_calibration_indices']:
        item = data.get(index)
        assert item['split'] == 'train'
        label, valid = geometry(data, item, scales)
        a, h = forward(rt, item, index)
        g = regression(head, h, label, valid)
        da, = torch.autograd.grad(a, h, retain_graph=True)
        dg, = torch.autograd.grad(g, h)
        norm = float(dg.float().norm())
        if norm > 0:
            norms.append(dict(index=index, sample=item['key'], action=float(da.float().norm()), geometry=norm))
    assert len(norms) >= 6
    weight = p['weight_calibration_H17_grad_ratio'] * median(n['action'] / n['geometry'] for n in norms)
    assert math.isfinite(weight) and 0 < weight < 1.
    return weight, norms


def update(rt, head, opt, head_opt, data, index, scales, weight, proof=False):
    item = data.get(index)
    assert item['split'] == 'train'
    label, valid = geometry(data, item, scales)
    rt.train_mode()
    opt.zero_grad(set_to_none=True)
    head_opt.zero_grad(set_to_none=True)
    action, native = forward(rt, item, index)
    readout = regression(head, native.detach(), label, valid)
    readout.backward()
    check = None
    if weight:
        head.requires_grad_(False)
        try:
            auxiliary = regression(head, native, label, valid)
            assert torch.equal(auxiliary.detach(), readout.detach())
            if proof and bool(valid.any()):
                dg, = torch.autograd.grad(auxiliary, native, retain_graph=True)
                regions = dg.float().reshape(1, 2, 14, 28, 2048)
                wrist = [float(regions[:, i, :, 14:].norm()) for i in (0, 1)]
                assert min(wrist) > 0 and not bool(regions[..., :14, :].any())
                params = [q for q in rt.e.transformer.parameters() if q.requires_grad]
                gradients = torch.autograd.grad(auxiliary, params, allow_unused=True, retain_graph=True)
                norm = math.sqrt(sum(float(g.float().square().sum()) for g in gradients if g is not None))
                assert norm > 0 and math.isfinite(norm)
                check = dict(wrist_T0=wrist[0], wrist_T1=wrist[1], external_direct_gradient=0., video_lora_gradient=norm)
            (action + weight * auxiliary).backward()
        finally:
            head.requires_grad_(True)
    else:
        action.backward()
    video_fm = None
    if item['future_valid'].all():
        video = rt.video_training_pass(item['current'], item['future_rgb'], 110000 + index)
        video.backward()
        video_fm = float(video.detach())
    gradient = torch.nn.utils.clip_grad_norm_([q for q in rt.model.parameters() if q.requires_grad], 1.)
    assert all(math.isfinite(float(v.detach())) for v in (gradient, action, readout))
    opt.step()
    head_opt.step()
    return dict(index=index, sample=item['key'], episode_index=item['episode_index'], action_FM=float(action.detach()),
                video_FM=video_fm, geometry_MSE=float(readout.detach()), valid_horizons=int(valid.sum()), proof=check)


@torch.no_grad()
def validate(rt, head, val, indices, scales):
    rt.model.eval()
    rows = []
    for index in indices:
        item = val.get(index)
        assert item['split'] == 'validation'
        label, valid = geometry(val, item, scales)
        action, memory = forward(rt, item, 200000 + index)
        predicted = normalized_actions(rt.predict_action(item['current'], 900 + index), rt.adapter.stats)
        mask = item['action_mask'][:, :6].astype(bool)
        mae = np.abs(predicted[:, :6] - item['actions'][:, :6])[mask].mean()
        am = float(action)
        geo = float(regression(head, memory, label, valid)) if bool(valid.any()) else None
        zero = float(label[valid].square().mean()) if bool(valid.any()) else None
        rows.append(dict(index=index, sample=item['key'], episode_index=item['episode_index'], action_FM=am,
                         action_MAE=float(mae), geometry_MSE=geo, zero_displacement_MSE=zero))
    fields = ('action_FM', 'action_MAE', 'geometry_MSE', 'zero_displacement_MSE')
    return dict(metrics={k: mean(r[k] for r in rows if r[k] is not None) for k in fields}, rows=rows)


def new_head():
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(127)
        head = nn.Linear(4 * 2048, 12).cuda()
    return head, torch.optim.AdamW(head.parameters(), lr=.001)


def check_restore(rt, opt, head, head_opt, data, p, first):
    prior = state(rt, opt)
    head_prior, head_opt_prior = cpu_copy(head.state_dict()), cpu_copy(head_opt.state_dict())
    action = rt.predict_action(first['current'], 7)
    native = io.BytesIO()
    geometry_state = io.BytesIO()
    torch.save(payload(rt, opt, START + STEPS, data.coverage_report(), p), native)
    torch.save(dict(head=head_prior, optimizer=head_opt_prior), geometry_state)
    with torch.no_grad():
        next(q for q in rt.model.parameters() if q.requires_grad).add_(.1)
        head.weight.mul_(0.)
        next(iter(opt.state.values()))['exp_avg'].add_(.01)
        next(iter(head_opt.state.values()))['exp_avg'].add_(.01)
        torch.rand(3, device='cuda')
    assert not torch.equal(head.weight.detach().cpu(), head_prior['weight'])
    native.seek(0)
    load_raw(native, rt, p, opt)
    geometry_state.seek(0)
    saved = torch.load(geometry_state, map_location='cpu', weights_only=True)
    head.load_state_dict(saved['head'])
    head_opt.load_state_dict(saved['optimizer'])
    assert same_values(state(rt, opt), prior) and np.array_equal(action, rt.predict_action(first['current'], 7))
    assert same_values(head_prior, cpu_copy(head.state_dict())) and same_values(head_opt_prior, cpu_copy(head_opt.state_dict()))
    assert rt.teacher is None and all(id(q) not in {id(r) for r in rt.model.parameters()} for q in head.parameters())


def run():
    device = allocation()
    assert_training_allowed()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'GPU_{job}'
    out.mkdir()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    original, cp = pinned_model('none')
    assert cp['sha256'] == p['source_checkpoint_sha256']
    rt = Runtime(out / 'runtime', 'none', inference=True)
    opt = optimizer(rt)
    data, val = Windows('train'), Windows('validation')
    scales = torch.as_tensor(p['target_scales'], device='cuda', dtype=torch.float32)
    v = p['clean_validation_indices']
    first = val.get(v[0])
    arms, start_sha = {}, None
    for arm in ARMS:
        loaded = load(cp['receipt'], rt, original, opt)
        assert loaded['step'] == START and loaded['coverage']['split'] == 'train'
        del loaded
        head, head_opt = new_head()
        head_initial_sha = fingerprint(head)
        if start_sha is None:
            start_sha = fingerprint(rt.model)
            weight, calibration = calibrate(rt, head, data, p, scales)
            initial = validate(rt, head, val, v, scales)
            write(out / 'initial.json', dict(calibrated_weight=weight, calibration=calibration, initial=initial))
        else:
            assert start_sha == fingerprint(rt.model) and head_initial_sha == arms[ARMS[0]]['initial_head_sha']
        trace = []
        for index in p['train_indices']:
            w = weight if arm == ARMS[1] else 0.
            trace.append(update(rt, head, opt, head_opt, data, index, scales, w, proof=index < START + 3))
            if len(trace) % 8 == 0:
                write(out / f'{arm}_progress.json', dict(trace=trace, updates=len(trace)))
                print('CLEAN_WRIST_GEOMETRY_UPDATES', arm, len(trace), flush=True)
        end = validate(rt, head, val, v, scales)
        check_restore(rt, opt, head, head_opt, data, p, first)
        arms[arm] = dict(final=end, trace=trace, initial_head_sha=head_initial_sha, parameters=fingerprint(rt.model),
                         exact_restore=True, no_geometry_module_in_inference=True)
        write(out / f'{arm}_completed.json', arms[arm])
    left, right = [arms[arm]['trace'] for arm in ARMS]
    assert [r['sample'] for r in left] == [r['sample'] for r in right]
    assert dict(left[0], proof=right[0]['proof']) == right[0] and any(r['proof'] for r in right)
    assert arms[ARMS[0]]['parameters'] != arms[ARMS[1]]['parameters']
    write(out / 'completed.json', dict(utc=now(), status='completed_matched_clean_geometry_qualification', job=job,
          node=device['NodeList'], plan_sha256=p['identity_sha256'], arm_results=arms, initial=initial,
          calibrated_weight=weight, training_samples=len({x['sample'] for x in left}), per_arm_updates=STEPS,
          native_initial_sha=start_sha, Plus_images_or_rollouts=0, retained_new_checkpoints=0))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(self_test())
    elif args.freeze:
        freeze()
    else:
        run()
