"""Qualify local wrist alignment on the spatial information missing from pose."""

import gc
import os
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from v6.data import Windows
from v6.readout import tensor_digest
from v33.common import allocation, digest, now, sha, write
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v98_native_relation_qualification.runtime import optimizer
from v100_native_relation_evaluation.inference import pinned_model
from v107_action_key_main.common import assert_training_allowed
from v124_future_noise_medoid.consensus import normalized_actions
from v124_future_noise_medoid.screen import checked as native_plan, restore
from v129_motion_correspondence.qualify import actor
from v136_wrist_local_tracking.qualify import check_resume
from v137_event_waypoint.mine import fit as linear_fit
from v142_projected_grasp.wrist_readout import coordinates, visual_summary, wrist_context
from v143_spatial_grasp_policy.qualify import check_slots, checked as matched_schedule, spec

from .prepare import BASE, TARGETS, key


ARMS = ('detached', 'aligned')
FRACTION = .15
LOCAL_SIGMA = 1.5


def normalized_wrist(hidden, projection):
    wrist = wrist_context(hidden.float())
    return F.layer_norm(wrist, (wrist.shape[-1],)) @ projection


class SpatialResidual(nn.Module):
    def __init__(self, projection, feature_mean, feature_scale, weight, bias):
        super().__init__()
        self.register_buffer('projection', projection)
        self.register_buffer('grid', coordinates())
        self.register_buffer('feature_mean', torch.as_tensor(feature_mean, dtype=torch.float32))
        self.register_buffer('feature_scale', torch.as_tensor(feature_scale, dtype=torch.float32))
        self.output = nn.Linear(len(feature_mean), 2)
        with torch.no_grad():
            self.output.weight.copy_(torch.as_tensor(weight.T, dtype=torch.float32))
            self.output.bias.copy_(torch.as_tensor(bias, dtype=torch.float32))

    def forward(self, hidden, pose_prior):
        reduced = normalized_wrist(hidden, self.projection)
        visual = visual_summary(reduced, pose_prior, LOCAL_SIGMA, self.grid)
        return self.output((visual - self.feature_mean) / self.feature_scale)


def ridge_parameters(features, targets):
    centre = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), .015)
    x = np.column_stack((np.ones(len(features)), (features - centre) / scale))
    n = len(x)
    penalty = np.eye(x.shape[1]) * .08
    penalty[0, 0] = 0.
    coefficient = np.linalg.solve(x.T @ x / n + penalty, x.T @ targets / n)
    return centre, scale, coefficient[1:], coefficient[0]


def tests():
    rng = np.random.default_rng(145)
    x, y = rng.normal(size=(30, 9)), rng.normal(size=(30, 2))
    data = ridge_parameters(x, y)
    centre, scale, weight, bias = data
    assert np.allclose(((x - centre) / scale) @ weight + bias, linear_fit(x,y,x))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(145)
        head = SpatialResidual(torch.randn(12,3), *data)
        activation = torch.randn(1, 784, 12, requires_grad=True)
        value = head(activation, torch.tensor([.02, .05])).square().sum()
        grad, = torch.autograd.grad(value, activation)
        check_slots(grad)
    return dict(original_ridge_formula_verified=True, direct_gradient_only_on_current_wrist=True)


@torch.no_grad()
def features(rt, projection, rows, split):
    data = Windows(split)
    grid = coordinates('cuda')
    local, wide = [], []
    rt.model.eval()
    for j, row in enumerate(rows):
        item = data.at(spec(row))
        current = item['current']
        seed = 145000 + row['episode'] * 10000 + row['frame']
        hidden, mapping = rt.action_conditioning_pass(current, seed)
        assert not mapping['GT_future_in_condition'] and mapping['camera_order'] == ['external','wrist']
        wrist = normalized_wrist(hidden[17], projection)
        prior = torch.tensor(row['prior_xy'], dtype=torch.float32, device='cuda')
        local.append(visual_summary(wrist, prior, LOCAL_SIGMA, grid).cpu().numpy())
        wide.append(visual_summary(wrist, torch.zeros_like(prior), 6., grid).cpu().numpy())
        if (j + 1) % 100 == 0:
            print('GRASP_RESIDUAL_FROZEN', split, j+1, flush=True)
    return np.stack(local).astype(np.float64), np.stack(wide).astype(np.float64)


def geometry_scores(rows, predicted):
    truth = np.array([r['residual_tokens'] for r in rows])
    values = np.linalg.norm(predicted - truth, axis=1)
    return dict(mean=float(values.mean()), median=float(np.median(values)), rows=values.tolist())


@torch.no_grad()
def action_validation(rt, indices):
    val = Windows('validation')
    values = []
    rt.model.eval()
    for i in indices:
        item = val.get(i)
        prediction = normalized_actions(rt.predict_action(item['current'], 143000+i), rt.adapter.stats)
        error = np.abs(prediction[:, :6]-item['actions'][:, :6])
        valid = item['action_mask'][:, :6].astype(bool)
        values.append(dict(key=item['key'], mae=float(error[valid].mean()), first_four=float(error[:4][valid[:4]].mean())))
    return dict(mae=mean(r['mae'] for r in values), first_four=mean(r['first_four'] for r in values), rows=values)


def extra(head, hidden, label):
    prior, target = (torch.as_tensor(label[f], device='cuda', dtype=torch.float32) for f in ('prior_xy','residual_tokens'))
    return F.smooth_l1_loss(head(hidden, prior), target)


def initialize_optimizer(rt):
    opt = optimizer(rt)
    locked, source = pinned_model('none')
    loaded = load(source['receipt'], rt, locked, opt)
    assert loaded['step'] == 5000 and loaded['coverage']['split'] == 'train' and rt.teacher is None
    return opt


def calibrate(rt, head, data, labels):
    ratios = []
    rt.train_mode()
    for i, label in enumerate(labels):
        action, hidden = actor(rt, data.at(spec(label)), 10000+i)
        gradient, = torch.autograd.grad(action, hidden, retain_graph=True)
        residual, = torch.autograd.grad(extra(head, hidden, label), hidden)
        check_slots(residual)
        ga, gh = (float(x.float().norm()) for x in (gradient, residual))
        assert min(ga,gh)>0 and np.isfinite(ga+gh)
        ratios.append(dict(action=ga, residual=gh, window=spec(label)))
    return FRACTION*median(r['action']/r['residual'] for r in ratios), ratios


def update(rt, head, opt, aux_opt, item, rule, label, weight, aligned, inspect):
    index = rule['index']
    assert item['split'] == 'train'
    rt.train_mode()
    opt.zero_grad(set_to_none=True)
    aux_opt.zero_grad(set_to_none=True)
    action, hidden = actor(rt, item, index)
    auxiliary = extra(head, hidden if aligned else hidden.detach(), label) if label else None
    proof = None
    if inspect and auxiliary is not None:
        trainable = [w for w in rt.e.transformer.parameters() if w.requires_grad]
        direct, *upstream = torch.autograd.grad(auxiliary, [hidden,*trainable], retain_graph=True, allow_unused=True)
        norm = sum(float(q.float().square().sum()) for q in upstream if q is not None)**.5
        if aligned:
            check_slots(direct)
            assert norm>0
        else:
            assert direct is None and norm==0
        proof = dict(auxiliary_video_LoRA_norm=norm, direct_current_wrist_only=aligned)
    action.backward(retain_graph=bool(aligned and label))
    if auxiliary is not None:
        assert torch.isfinite(auxiliary)
        (weight*auxiliary).backward()
        aux_opt.step()
    video = None
    if item['future_valid'].all():
        video = rt.video_training_pass(item['current'], item['future_rgb'], 110000+index)
        assert torch.isfinite(video)
        video.backward()
    g = torch.nn.utils.clip_grad_norm_([p for p in rt.model.parameters() if p.requires_grad], 1.)
    assert torch.isfinite(action) and torch.isfinite(g)
    opt.step()
    return dict(step=index+1, key=item['key'], action=float(action.detach()),
                auxiliary=float(auxiliary.detach()) if auxiliary is not None else None,
                video=float(video.detach()) if video is not None else None, gradient=proof)


def final_geometry(rt, head, rows):
    local, _ = features(rt,head.projection,rows,'validation')
    with torch.no_grad():
        raw = torch.as_tensor(local, dtype=torch.float32, device='cuda')
        output = head.output((raw - head.feature_mean)/head.feature_scale).cpu().numpy()
    return geometry_scores(rows,output)


def run():
    device = allocation()
    assert_training_allowed()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    test = tests()
    cpu = read(BASE/'CPU_completed.json')
    assert cpu['checks']==test and all(sha(k)==v for k,v in cpu['source_sha256'].items())
    source = read(TARGETS)
    assert source['identity_sha256'] == digest({k:v for k,v in source.items() if k!='identity_sha256'})
    assert source['clean_only'] and source['future_delay_is_not_a_predictor'] and all(sha(k)==v for k,v in source['sources'].items())
    schedule = matched_schedule()
    assert schedule['identity_sha256'] == source['matched_v143_schedule'] and len(schedule['train']) == 128
    wrist_plan = native_plan()
    assert wrist_plan['checkpoint_sha256'] == schedule['native_sha256']
    out = BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    train, val = (source['data'][name] for name in ('train','validation'))
    lookup = {key(row):row for row in train}
    projection = torch.randn((2048,32),generator=torch.Generator().manual_seed(142))/32**.5
    rt = restore(out/'detached',wrist_plan)
    before = fingerprint(rt.model)
    x, z = (features(rt,projection.cuda(),rows,name) for rows,name in ((train,'train'),(val,'validation')))
    assert fingerprint(rt.model) == before
    target = np.asarray([r['residual_tokens'] for r in train])
    parameters = ridge_parameters(x[0],target)
    frozen = dict(pose=geometry_scores(val,np.zeros((len(val),2))))
    for j, arm in enumerate(('local','wide')):
        frozen[arm] = geometry_scores(val,linear_fit(x[j],target,z[j]))
    write(out/'frozen_clean.json',dict(scores=frozen, source_sha256=sha(TARGETS), windows=len(val)))
    if frozen['local']['mean'] >= frozen['pose']['mean'] or frozen['local']['median'] >= frozen['pose']['median']:
        write(out/'completed.json',dict(status='frozen_local_features_did_not_beat_pose',frozen=frozen,updates=0,rollouts=0))
        return
    init_actions = action_validation(rt,schedule['hold_action'])
    tests_plan = dict(identity_sha256=source['identity_sha256'],sources=source['sources'],train=schedule['train'])
    ref = [Windows('validation').spec(schedule['hold_action'][0])]
    results = {}
    for arm in ARMS:
        if arm == 'aligned':
            rt = restore(out/arm,wrist_plan)
            assert fingerprint(rt.model) == before
        opt = initialize_optimizer(rt)
        with torch.random.fork_rng(devices=[]):
            head = SpatialResidual(projection,*parameters).cuda()
        aux_opt = torch.optim.AdamW(head.parameters(),lr=2e-4,weight_decay=.001)
        if arm == ARMS[0]:
            head_start = tensor_digest(head)
            weight,details = calibrate(rt,head,Windows('train'),[lookup[key(r)] for r in schedule['calibration']])
        else:
            assert tensor_digest(head) == head_start
        rows, gradient, data = [], None, Windows('train')
        for rule in schedule['schedule'][:len(schedule['train'])]:
            label = lookup[key(rule['label'])] if rule['label'] else None
            row = update(rt,head,opt,aux_opt,data.at(rule['window']),rule,label,weight,arm=='aligned',gradient is None)
            rows.append(row)
            gradient = gradient or row['gradient']
            if len(rows)%16 == 0:
                write(out/f'{arm}_progress.json',dict(arm=arm,step=row['step'],rows=rows))
                print('GRASP_RESIDUAL_UPDATES',arm,row['step'],flush=True)
        metrics = dict(actions=action_validation(rt,schedule['hold_action']),geometry=final_geometry(rt,head,val))
        assert check_resume(rt,head,opt,aux_opt,data,ref,tests_plan)
        results[arm] = dict(updates=rows,gradient=gradient,validation=metrics,exact_checkpoint_roundtrip=True)
        del rt,head,opt,aux_opt
        gc.collect();torch.cuda.empty_cache()
    assert [r['key'] for r in results['detached']['updates']] == [r['key'] for r in results['aligned']['updates']]
    write(out/'completed.json',dict(status='complete_clean_spatial_residual_qualification',utc=now(),device=device,tests=test,
          sources={str(p):sha(p) for p in (Path(__file__),TARGETS,BASE/'QUALIFY_GPU.sbatch')},
          frozen=frozen,initial_actions=init_actions,results=results,weight=weight,calibration=details,
          updates=256,rollouts=0,Plus_frames=0,persistent_models=0))


if __name__=='__main__':
    run()
