"""Test action-grounded cross-episode consistency on the actual native wrist tokens."""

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
from torch.nn import functional as F

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v84_head_fit.checkpoint import load as raw_load, payload
from v92_checkpoint_io.checkpoint import load
from v98_native_relation_qualification.qualify import state
from v98_native_relation_qualification.runtime import Runtime, optimizer
from v100_native_relation_evaluation.inference import pinned_model
from v107_action_key_main.common import assert_training_allowed
from v124_future_noise_medoid.consensus import normalized_actions
from v127_egocentric_geometry.qualify import wrist_delta

from .mine import BASE, PLAN as MINED


PLAN = BASE / 'plan.json'
START, STEPS = 5000, 64
ARMS = ('matched_native', 'correspondence')


def read(path):
    return json.loads(Path(path).read_text())


def margins(anchor, positive, negative):
    a, p, n = (F.normalize(wrist_delta(x), dim=-1, eps=1e-6) for x in (anchor, positive.detach(), negative.detach()))
    return (a * p).sum(dim=-1), (a * n).sum(dim=-1)


def loss(anchor, positive, negative):
    close, far = margins(anchor, positive, negative)
    return F.softplus((.10 + far - close) / .20).mean()


def self_test():
    seed = torch.Generator().manual_seed(129)
    a, p, n = [torch.rand((1, 784, 16), generator=seed).requires_grad_(True) for _ in range(3)]
    assert float(loss(a, a, n).detach()) < float(loss(a, n, a).detach())
    loss(a, p, n).backward()
    assert p.grad is n.grad is None
    gradient = a.grad.reshape(1, 2, 14, 28, 16)
    assert all(bool(gradient[:, t, :, 14:].any()) for t in (0, 1)) and not bool(gradient[:, :, :, :14].any())
    return dict(action_matched_pair_rewarded=True, anchor_current_future_wrist_gradient=True,
                no_anchor_external_or_partner_gradient=True)


def freeze():
    assert not PLAN.exists()
    data = read(MINED)
    assert data['identity_sha256'] == digest({k: v for k, v in data.items() if k != 'identity_sha256'})
    account = subprocess.check_output(['sacct', '-n', '-P', '-j', data['cpu_job'], '-o', 'JobID,State,ExitCode'], text=True)
    handle = f"{data['cpu_job']}.{data['cpu_step']}"
    assert f'{handle}|COMPLETED|0:0' in account.splitlines()
    assert data['clean_only'] and not data['model_or_plus_data_read']
    _, reference = pinned_model('none')
    assert reference['step'] == START
    matched = {r['index']: r for r in data['records'] if START <= r['index'] < START + STEPS}
    calibration = [r for r in data['records'] if START + 100 <= r['index'] < START + 130][:8]
    validation = [r for task in range(10) for r in [d for d in data['validation_records'] if d['anchor']['task_index'] == task][:2]]
    assert len(matched) >= 32 and len(calibration) == 8 and len(validation) >= 14
    paths = (Path(__file__), MINED, BASE / 'QUALIFY_GPU.sbatch', ROOT / 'alignment/src/runtime.py',
             ROOT / 'alignment/v127_egocentric_geometry/qualify.py', ROOT / 'dataset_split_v3.json')
    p = dict(utc=now(), cpu_mining_job=handle, native_source=reference['sha256'], train_indices=list(range(START, START + STEPS)),
             matched={str(i): r for i, r in matched.items()}, weight_calibration=calibration, validation=validation,
             arms=list(ARMS), model_input='native current observation and original future-noise latent only',
             sources={str(path): sha(path) for path in paths}, tests=self_test(), train_and_validation_clean_only=True)
    p['identity_sha256'] = digest(p)
    write(PLAN, p)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == f for path, f in p['sources'].items()) and p['tests'] == self_test()
    return p


@torch.no_grad()
def extra_memory(rt, current, seed):
    prep = rt.prepare_current(current, seed, 1)
    sigma = prep['scheduler'].sigmas[0].to(device='cuda', dtype=rt.e.transformer.dtype).reshape(1)
    _, h = rt.forward_video(prep, prep['z'], sigma, (17,))
    assert h[17].shape == (1, 784, 2048) and not h[17].requires_grad
    return h[17], prep['z']


def branches(rt, data, correspondence, seed):
    outputs = [extra_memory(rt, data.at(correspondence[role])['current'], seed) for role in ('positive', 'negative')]
    assert torch.equal(outputs[0][1], outputs[1][1])
    return outputs[0][0], outputs[1][0]


def actor(rt, item, index):
    hidden, meta = rt.action_conditioning_pass(item['current'], 100000 + index)
    assert hidden[17].shape == (1, 784, 2048) and not meta['GT_future_in_condition']
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(500000 + index)
        torch.cuda.manual_seed_all(500000 + index)
        action = rt.action_loss(rt.memories(hidden, item['current']), item)
    return action, hidden[17]


def calibrate(rt, data, correspondences):
    rt.train_mode()
    evidence = []
    for pair in correspondences:
        index = pair['index']
        pos, neg = branches(rt, data, pair, 100000 + index)
        action, hidden = actor(rt, data.at(pair['anchor']), index)
        auxiliary = loss(hidden, pos, neg)
        grad_action, = torch.autograd.grad(action, hidden, retain_graph=True)
        grad_aux, = torch.autograd.grad(auxiliary, hidden)
        evidence.append(dict(index=index, action=float(grad_action.float().norm()), contrast=float(grad_aux.float().norm())))
    assert all(min(r['action'], r['contrast']) > 0. for r in evidence)
    value = .2 * median(r['action'] / r['contrast'] for r in evidence)
    assert math.isfinite(value) and 0. < value < 1.
    return value, evidence


def update(rt, data, index, pair, opt, weight, probe):
    rt.train_mode()
    item = data.get(index)
    assert item['split'] == 'train'
    opt.zero_grad(set_to_none=True)
    if pair:
        assert pair['anchor'] == data.spec(index)
        p, n = branches(rt, data, pair, 100000 + index)
    fm, h = actor(rt, item, index)
    auxiliary = loss(h, p, n) if pair else h.float().new_zeros(())
    gradients = None
    if pair and weight and probe:
        influence, = torch.autograd.grad(auxiliary, h, retain_graph=True)
        region = influence.float().reshape(1, 2, 14, 28, 2048)
        a, b = (float(region[:, t, :, 14:].norm()) for t in (0, 1))
        q = [value for value in rt.e.transformer.parameters() if value.requires_grad]
        video = torch.autograd.grad(auxiliary, q, allow_unused=True, retain_graph=True)
        norm = math.sqrt(sum(float(x.float().square().sum()) for x in video if x is not None))
        assert min(a, b, norm) > 0 and not bool(region[:, :, :, :14].any())
        gradients = dict(current_wrist=a, future_wrist=b, native_video_lora=norm, external_direct_gradient=0.,
                         partner_detached=not p.requires_grad and not n.requires_grad)
    (fm + weight * auxiliary).backward()
    video_value = None
    if item['future_valid'].all():
        video_loss = rt.video_training_pass(item['current'], item['future_rgb'], 110_000 + index)
        video_loss.backward()
        video_value = float(video_loss.detach())
    limit = torch.nn.utils.clip_grad_norm_([x for x in rt.model.parameters() if x.requires_grad], 1.)
    assert torch.isfinite(limit) and torch.isfinite(fm) and torch.isfinite(auxiliary)
    opt.step()
    return dict(index=index, sample=item['key'], action_FM=float(fm.detach()), contrast=float(auxiliary.detach()),
                video_FM=video_value, used_pair=bool(pair), gradients=gradients)


@torch.no_grad()
def validate(rt, data, p):
    rt.model.eval()
    rows = []
    for pair in p['validation']:
        index = pair['index']
        item = data.at(pair['anchor'])
        f, h = actor(rt, item, 300000 + index)
        pos, neg = branches(rt, data, pair, 400000 + index)
        close, far = margins(h, pos, neg)
        action = normalized_actions(rt.predict_action(item['current'], 900 + index), rt.adapter.stats)
        valid = item['action_mask'][:, :6].astype(bool)
        mae = np.abs(action[:, :6] - item['actions'][:, :6])[valid].mean()
        rows.append(dict(index=index, episode=item['episode_index'], sample=item['key'], action_FM=float(f),
                         action_MAE=float(mae), positive_cosine=float(close), negative_cosine=float(far), margin=float(close-far)))
    return dict(metrics={k: mean(x[k] for x in rows) for k in ('action_FM', 'action_MAE', 'margin')},
                positive_ranked_first=sum(x['margin'] > 0 for x in rows), rows=rows)


def run():
    info = allocation()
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
    model_plan, cp = pinned_model('none')
    assert cp['sha256'] == p['native_source']
    rt = Runtime(out / 'runtime', 'none', inference=True)
    opt = optimizer(rt)
    train, val = Windows('train'), Windows('validation')
    arms, initial_id = {}, None
    for arm in ARMS:
        saved = load(cp['receipt'], rt, model_plan, opt)
        assert saved['step'] == START and saved['coverage']['split'] == 'train'
        del saved
        if initial_id is None:
            initial_id = fingerprint(rt.model)
            weight, proof = calibrate(rt, train, p['weight_calibration'])
            initial = validate(rt, val, p)
            write(out / 'initial.json', dict(weight=weight, calibration=proof, validation=initial))
        else:
            assert fingerprint(rt.model) == initial_id
        trace, measured = [], False
        for i in p['train_indices']:
            actual_weight = weight if arm == ARMS[1] else 0.
            r = update(rt, train, i, p['matched'].get(str(i)), opt, actual_weight, not measured)
            measured |= bool(r['gradients'])
            trace.append(r)
            if len(trace) % 8 == 0:
                write(out / f'{arm}_progress.json', dict(completed=len(trace), updates=trace))
                print('MOTION_CORRESPONDENCE_UPDATES', arm, len(trace), flush=True)
        final = validate(rt, val, p)
        prior = state(rt, opt)
        current = val.at(p['validation'][0]['anchor'])['current']
        action = rt.predict_action(current, 7)
        buffer = io.BytesIO()
        torch.save(payload(rt, opt, START + STEPS, train.coverage_report(), p), buffer)
        with torch.no_grad():
            next(t for t in rt.model.parameters() if t.requires_grad).add_(.02)
            next(iter(opt.state.values()))['exp_avg'].add_(.01)
            torch.rand(3, device='cuda')
        buffer.seek(0)
        raw_load(buffer, rt, p, opt)
        assert same_values(prior, state(rt, opt)) and np.array_equal(action, rt.predict_action(current, 7))
        assert rt.teacher is None and len(rt.model.action_model.routing_trace) == 32
        arms[arm] = dict(updates=trace, validation=final, fingerprint=fingerprint(rt.model), exact_restore=True)
        write(out / f'{arm}_completed.json', arms[arm])
    a, b = [arms[arm]['updates'] for arm in ARMS]
    assert [z['sample'] for z in a] == [z['sample'] for z in b] and any(z['gradients'] for z in b)
    assert arms[ARMS[0]]['fingerprint'] != arms[ARMS[1]]['fingerprint']
    write(out / 'completed.json', dict(utc=now(), status='completed_matched_wrist_correspondence', job=job,
          node=info['NodeList'], plan_sha256=p['identity_sha256'], initial=initial, arms=arms, calibrated_weight=weight,
          updates_per_arm=STEPS, training_correspondences=len(p['matched']), Plus_data_or_rollouts=0,
          online_head_or_teacher=False, new_shared_checkpoints=0))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    freeze() if parser.parse_args().freeze else run()
