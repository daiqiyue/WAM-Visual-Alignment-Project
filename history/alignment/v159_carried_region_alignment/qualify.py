"""Align action-facing external memory to regions tracked in original clean video."""

from argparse import ArgumentParser
from pathlib import Path
import json
import os
from statistics import mean, median

import numpy as np
import torch
from torch.nn import functional as F

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load
from v98_native_relation_qualification.runtime import optimizer
from v100_native_relation_evaluation.inference import pinned_model
from v107_action_key_main.common import assert_training_allowed
from v124_future_noise_medoid.consensus import normalized_actions
from v124_future_noise_medoid.screen import checked as native_plan, restore
from v154_wrist_metric_correspondence.qualify import roundtrip
from v157_clean_carried_regions import region_probe as probe


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
START, STEPS, FULL_STEPS = 5000, 512, 5000
ARMS = ('detached', 'aligned')


def read(path):
    return json.loads(Path(path).read_text())


def raw_weights(x, y):
    width = x.shape[-1]
    query = np.zeros((width, 196, width), dtype=np.float64)
    query[:, 1, :] = np.eye(width)
    score = probe.fit(x, y, query)
    weights = score[:, 1] - score[:, 0]
    raw = x[:3] @ weights
    known = probe.fit(x, y, x[:3])
    assert np.allclose(raw - raw[:, :1], known - known[:, :1], atol=1e-6)
    return weights


def current_external(memory):
    return memory.reshape(2, 14, 28, memory.shape[-1])[0, :, :14].float().reshape(196, memory.shape[-1])


def confirm_gradient(gradient):
    v = gradient.reshape(2, 14, 28, gradient.shape[-1])
    assert bool(v[0, :, :14].any()) and not bool(v[0, :, 14:].any()) and not bool(v[1].any())


def tests():
    x = np.zeros((3, 196, 2))
    x[:, 20, 0] = 1
    target = np.stack([probe.target([probe.GRID[20]])] * 3)
    weights = raw_weights(x, target)
    m = torch.zeros((1, 784, 8), requires_grad=True)
    current_external(m).sum().backward()
    confirm_gradient(m.grad)
    assert weights[0] > 0 and weights[1] == 0
    return dict(frozen_readout_weights_recovered=True, auxiliary_direct_gradient_current_external=True)


def freeze():
    assert_training_allowed()
    assert not PLAN.exists()
    proof_path = probe.BASE / 'region_verified.json'
    proof = read(proof_path)
    source = probe.BASE / f"REGION_{proof['job']}" / 'completed.json'
    assert sha(source) == proof['source_sha256'] and proof['episode_bootstrap_95'][1] < 0
    p = read(probe.PLAN)
    assert p['identity_sha256'] == read(source)['plan'] and p['original_clean_only']
    labels = sorted(p['rows']['train'], key=lambda r: digest(['carried_regions_159', r['window']]))
    assert len(labels) == 106 and len(p['rows']['validation']) == 22
    assert not {r['window']['episode_index'] for r in labels} & {r['window']['episode_index'] for r in p['rows']['validation']}
    train = Windows('train')
    # Give the ordinary sampler its own cursor. Skipping every fourth index in
    # that sampler would omit some task/episode positions because it cycles ten tasks.
    standard = iter(range(START, START + FULL_STEPS))
    rows = []
    for i in range(FULL_STEPS):
        index = START + i
        label = labels[(i // 4) % len(labels)] if i % 4 == 3 else None
        rows.append(dict(index=index, window=label['window'] if label else train.spec(next(standard)), label=label))
    assert len({r['window']['episode_index'] for r in rows[:STEPS] if r['label']}) == 106
    assert len({r['window']['episode_index'] for r in rows}) == 308
    _, model = pinned_model('none')
    inputs = (Path(__file__), probe.PLAN, Path(probe.__file__), probe.BASE / 'probe.py', proof_path, source,
              BASE / 'QUALIFY_GPU.sbatch', BASE / 'audit.py', BASE / 'VERIFY_CPU.sbatch', ROOT / 'dataset_split_v3.json')
    lock = dict(utc=now(), start=START, short_steps=STEPS, both_arms=list(ARMS), schedule=rows,
                calibration=labels[-8:], clean_action_indices=native_plan()['validation_indices'], clean_only=True,
                native_sha256=model['sha256'], frozen_readout='train-only position+first-reader linear probe weights',
                grad_fraction=.15, tests=tests(), sources={str(x): sha(x) for x in inputs})
    lock['identity_sha256'] = digest(lock)
    write(PLAN, lock)
    print('all 106 labelled clean demonstrations covered in the 512-step matched screen', flush=True)


def feature_design(row):
    grid = probe.GRID
    xy = (grid - 127.5) / 128
    rel = (grid - np.asarray(row['grip'])) / 128
    base = np.column_stack((xy, xy**2, rel, rel**2, np.linalg.norm(rel, axis=1)))
    return np.column_stack((base, (base[:, :, None] * np.eye(10)[row['window']['task_index']]).reshape(196, -1)))


def point_loss(memory, row, head):
    projection, weights = head
    design = torch.tensor(feature_design(row), dtype=torch.float32, device=memory.device)
    visual = F.layer_norm(current_external(memory), (2048,)) @ projection
    logits = torch.cat((design, visual), dim=1) @ weights
    label = torch.tensor(probe.target(row['points']), dtype=torch.float32, device=memory.device)
    return -(label * logits.log_softmax(0)).sum()


def actor(rt, item, i):
    hidden, meta = rt.action_conditioning_pass(item['current'], 100000+i)
    assert not meta['GT_future_in_condition'] and meta['camera_order'] == ['external', 'wrist']
    memories = rt.memories(hidden, item['current'])
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(500000+i)
        torch.cuda.manual_seed_all(500000+i)
        loss = rt.action_loss(memories, item)
    return loss, memories[0]


def calibrate(rt, head, windows):
    data = Windows('train')
    rows = []
    rt.train_mode()
    for j, row in enumerate(windows):
        loss, mem = actor(rt, data.at(row['window']), START + FULL_STEPS + j)
        g, = torch.autograd.grad(loss, mem, retain_graph=True)
        h, = torch.autograd.grad(point_loss(mem, row, head), mem)
        confirm_gradient(h)
        rows.append([float(g.float().norm()),float(h.float().norm())])
    assert all(min(r) > 0 and np.isfinite(r).all() for r in rows)
    return .15 * median(x/y for x,y in rows), rows


def update(rt, opt, data, row, head, coefficient, inspect=False):
    i, label = row['index'], row['label']
    item = data.at(row['window'])
    assert item['split'] == 'train'
    rt.train_mode()
    opt.zero_grad(set_to_none=True)
    action, mem = actor(rt, item, i)
    aux = point_loss(mem if coefficient else mem.detach(), label, head) if label else None
    evidence = None
    if inspect and label:
        if coefficient:
            video = [x for x in rt.e.transformer.parameters() if x.requires_grad]
            g, *rest = torch.autograd.grad(aux, [mem, *video], allow_unused=True, retain_graph=True)
            confirm_gradient(g)
            grad = sum(float(v.float().square().sum()) for v in rest if v is not None) ** .5
            assert grad > 0
        else:
            assert not aux.requires_grad
            grad = 0.
        evidence = dict(video_lora_gradient=grad, direct_external_current_only=bool(coefficient))
    loss = action + coefficient * aux if label and coefficient else action
    loss.backward()
    video_loss = None
    if item['future_valid'].all():
        value = rt.video_training_pass(item['current'], item['future_rgb'], 110000+i)
        value.backward()
        video_loss = float(value.detach())
    clip = torch.nn.utils.clip_grad_norm_([v for v in rt.model.parameters() if v.requires_grad], 1.)
    assert torch.isfinite(clip) and torch.isfinite(loss)
    opt.step()
    return dict(step=i+1, key=item['key'], action=float(action.detach()), video=video_loss,
                focal_nll=float(aux.detach()) if aux is not None else None, gradient=evidence)


@torch.no_grad()
def validate(rt, p, head):
    data = Windows('validation')
    rt.model.eval()
    rows, geometry = [], []
    for i in p['clean_action_indices']:
        item = data.get(i)
        physical = normalized_actions(rt.predict_action(item['current'], 157800+i), rt.adapter.stats)
        error = np.abs(physical[:,:6]-item['actions'][:,:6])
        valid = item['action_mask'][:,:6].astype(bool)
        rows.append(dict(key=item['key'], mae=float(error[valid].mean()), first_four=float(error[:4][valid[:4]].mean())))
    for r in read(probe.PLAN)['rows']['validation']:
        item = data.at(r['window'])
        w = r['window']
        h, meta = rt.action_conditioning_pass(item['current'], 157100+w['episode_index']*10000+w['frame'])
        assert not meta['GT_future_in_condition']
        value = point_loss(rt.memories(h,item['current'])[0],r,head)
        geometry.append(dict(key=item['key'], task=w['task_index'], nll=float(value)))
    return dict(rows=rows, geometry=geometry, mae=mean(r['mae'] for r in rows), first_four=mean(r['first_four'] for r in rows),
                nll=mean(r['nll'] for r in geometry))


def run():
    device = allocation()
    assert_training_allowed()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k,v in p.items() if k != 'identity_sha256'})
    assert all(sha(k)==v for k,v in p['sources'].items()) and tests() == p['tests']
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'GPU_{job}'
    out.mkdir()
    rt = restore(out/'runtime', native_plan())
    base, cp = pinned_model('none')
    assert cp['sha256'] == p['native_sha256'] and rt.teacher is None
    opt = optimizer(rt)
    assert load(cp['receipt'], rt, base, opt)['step'] == START
    native = fingerprint(rt.model)
    rt.model.eval()
    region = read(probe.PLAN)
    g, _, h = probe.features(rt, region['rows']['train'], 'train')
    label = np.stack([probe.target(r['points']) for r in region['rows']['train']])
    weights = raw_weights(np.concatenate((g,h),axis=-1), label)
    projection = torch.randn((2048,24), generator=torch.Generator().manual_seed(15701)).cuda()/24**.5
    head = projection, torch.as_tensor(weights, dtype=torch.float32, device='cuda')
    assert fingerprint(rt.model)==native and all(not x.requires_grad for x in head)
    initial = validate(rt,p,head)
    assert abs(initial['nll']-read(probe.BASE/'region_verified.json')['scores']['pose_grid_first_reader']['mean_nll']) < 2e-5
    scale, grad = calibrate(rt,head,p['calibration'])
    write(out/'initial.json',dict(calibration=grad,scale=scale,validation=initial))
    results = {}
    for arm in ARMS:
        load(cp['receipt'],rt,base,opt)
        assert fingerprint(rt.model)==native
        data,seen = Windows('train'),None
        log_path = out/f'{arm}.jsonl'
        with log_path.open('x',buffering=1) as log:
            for i,row in enumerate(p['schedule'][:STEPS],1):
                z = update(rt,opt,data,row,head,scale if arm=='aligned' else 0.,seen is None)
                seen = seen or z['gradient']
                log.write(json.dumps(z)+'\n')
                if i%64==0:
                    print('CARRIED_REGION_ACTUAL_UPDATES',arm,i,flush=True)
        assert seen is not None
        result = validate(rt,p,head)
        # The shared roundtrip writes a fixed step into its temporary fixture. Use
        # the actual 5512 value locally without changing the original module.
        from unittest.mock import patch
        from v154_wrist_metric_correspondence import qualify as original_roundtrip
        with patch.object(original_roundtrip,'UPDATES',STEPS):
            recovery = roundtrip(rt,opt,data,p)
        results[arm] = dict(validation=result, gradient=seen, restore=recovery, updates=STEPS, trace=sha(log_path))
        write(out/f'{arm}_complete.json',results[arm])
    write(out/'completed.json',dict(utc=now(),job=job,node=device['NodeList'],plan=p['identity_sha256'], results=results,
          updates_per_arm=STEPS,new_rollouts=0,shared_assets_created=0,original_clean_only=True,head_never_in_policy_input=True))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--freeze',action='store_true')
    freeze() if cli.parse_args().freeze else run()
