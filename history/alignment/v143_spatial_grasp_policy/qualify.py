"""Test spatial grasp supervision on the existing action-facing wrist tokens."""

import argparse
import gc
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from v6.data import Windows
from v6.readout import tensor_digest
from v33.common import ROOT, allocation, digest, now, sha, write
from v92_checkpoint_io.checkpoint import load
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v98_native_relation_qualification.runtime import optimizer
from v100_native_relation_evaluation.inference import pinned_model
from v107_action_key_main.common import assert_training_allowed
from v124_future_noise_medoid.consensus import normalized_actions
from v124_future_noise_medoid.screen import checked as native_plan, restore
from v129_motion_correspondence.qualify import actor
from v136_wrist_local_tracking.qualify import check_resume
from v142_projected_grasp.wrist_readout import coordinates, wrist_context


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
LABELS = BASE.parent / 'v142_projected_grasp'
START = 5000
SMOKE_STEPS = 128
NEXT_UPDATES = 5000
ARMS = ('detached', 'aligned')
SIGMA = .75


class GraspMap(nn.Module):
    def __init__(self, width=2048):
        super().__init__()
        self.patch_score = nn.Sequential(nn.Linear(width + 2, 48), nn.GELU(), nn.Linear(48, 1))
        self.register_buffer('grid', coordinates())

    def forward(self, hidden):
        wrist = wrist_context(hidden.float())
        values = torch.cat((F.layer_norm(wrist, (wrist.shape[-1],)), self.grid), dim=-1)
        return self.patch_score(values).reshape(-1)

    def target_loss(self, logits, target_xy):
        distance_in_tokens = (self.grid - target_xy) * 7
        probabilities = (-distance_in_tokens.square().sum(-1).flatten() / (2 * SIGMA**2)).softmax(0)
        return F.kl_div(logits.log_softmax(0), probabilities, reduction='sum')

    def expected_xy(self, logits):
        return logits.softmax(0) @ self.grid.reshape(-1, 2)


def tests():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(143)
        head = GraspMap(12)
        hidden = torch.randn(1, 784, 12, requires_grad=True)
        target = head.grid[3, 9]
        with torch.no_grad():
            perfect = -(head.grid - target).square().sum(-1).flatten() * 49 / (2 * SIGMA**2)
            assert abs(float(head.target_loss(perfect, target))) < 2e-6
            assert (head.expected_xy(perfect) - target).norm() < 1e-3
        logits = head(hidden)
        grad, = torch.autograd.grad(head.target_loss(logits, target), hidden, retain_graph=True)
        check_slots(grad)
        other = head.target_loss(head(hidden.detach()), head.grid[10, 2])
        assert torch.autograd.grad(other, hidden, allow_unused=True) == (None,)
    return {'pixel_centres_and_soft_targets': True, 'current_wrist_only': True, 'detached_actor_gradient': True}


def check_slots(gradient):
    grouped = gradient.reshape(2, 14, 2, 14, gradient.shape[-1])
    assert bool(grouped[0, :, 1].any())
    assert not bool(grouped[0, :, 0].any()) and not bool(grouped[1].any())


def spec(row):
    return dict(episode_index=row['episode'], task_index=row['task'], frame=row['frame'], split=row['split'])


def ordered_targets(rows):
    # Sort within each task deterministically, then interleave tasks and delays.
    groups = defaultdict(list)
    for row in rows:
        groups[row['task'], row['delay']].append(row)
    for values in groups.values():
        values.sort(key=lambda r: digest(['grasp_map_143', r['episode'], r['frame']]))
    labels = []
    for i in range(max(map(len, groups.values()))):
        labels.extend(values[i] for _, values in sorted(groups.items()) if i < len(values))
    return labels


def freeze():
    assert_training_allowed()
    assert not PLAN.exists()
    localization_path = LABELS / 'verified_wrist_readout.json'
    visibility_path = LABELS / 'hand_visibility_coverage.json'
    dense_path = LABELS / 'grasp_window_coverage.json'
    localization, visibility, dense = map(read, (localization_path, visibility_path, dense_path))
    assert localization['main_comparison_passed'] and localization['analysis']['all']['contrasts']['pose']['descriptive_95'][-1] < 0
    assert visibility['only_original_clean_proprio'] and dense['only_original_clean']
    assert all(sha(k) == v for d in (localization['source'], visibility['sources'], dense['sources']) for k, v in d.items())
    train = ordered_targets(visibility['geometric_positive_rows']['train'])
    val = dense['held_labels_unchanged_at8']
    assert len(train) == 1077 and len({r['episode'] for r in train}) == 283
    assert len(val) == 124 and len({r['episode'] for r in val}) == 71
    assert not {r['episode'] for r in train} & {r['episode'] for r in val}
    assert all(r['within_frustum'] and not r['hand_blocks'] and r['split'] == 'train' for r in train)
    assert all(r['within_frustum'] and r['delay'] == 8 and r['split'] == 'validation' for r in val)
    ds = Windows('train')
    indices = list(range(START, START + NEXT_UPDATES))
    schedule = []
    for i in indices:
        offset, phase = divmod(i - START, 4)
        target = train[offset % len(train)] if phase == 3 else None
        schedule.append(dict(index=i, window=spec(target) if target else ds.spec(i), label=target))
    assert len({r['window']['episode_index'] for r in schedule}) == 308
    assert len({(r['window']['episode_index'], r['window']['frame']) for r in schedule if r['label']}) == len(train)
    _, model = pinned_model('none')
    sources = (Path(__file__), BASE / 'QUALIFY_GPU.sbatch', localization_path, visibility_path, dense_path,
               ROOT / 'dataset_split_v3.json', BASE.parent / 'v129_motion_correspondence/qualify.py',
               BASE.parent / 'v136_wrist_local_tracking/qualify.py', BASE.parent / 'v124_future_noise_medoid/plan.json',
               BASE.parent / 'v100_native_relation_evaluation/inference.py', BASE.parent / 'v6/data.py')
    lock = dict(utc=now(), start=START, native_sha256=model['sha256'], arms=list(ARMS),
                train=indices[:SMOKE_STEPS], schedule=schedule, hold_target=val,
                hold_action=native_plan()['validation_indices'], calibration=train[-8:],
                gradient_fraction=.15, target_sigma_tokens=SIGMA, tests=tests(),
                planned_only_after_qualification=NEXT_UPDATES,
                clean_only=True, online_teacher=False, plus_used_for_selection=False,
                sources={str(p): sha(p) for p in sources})
    lock['identity_sha256'] = digest(lock)
    write(PLAN, lock)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(k) == v for k, v in p['sources'].items()) and p['tests'] == tests()
    return p


def initialize(folder, p):
    rt = restore(folder, native_plan())
    opt = optimizer(rt)
    sources, model = pinned_model('none')
    assert model['sha256'] == p['native_sha256'] and rt.teacher is None
    state = load(model['receipt'], rt, sources, opt)
    assert state['step'] == START and state['coverage']['split'] == 'train'
    del state
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(143)
        head = GraspMap().cuda()
    head_opt = torch.optim.AdamW(head.parameters(), lr=2e-4, weight_decay=.001)
    return rt, head, opt, head_opt


def target(row):
    return torch.tensor(row['label_xy'], dtype=torch.float32, device='cuda')


def calibrate(rt, head, train, p):
    rows = []
    rt.train_mode()
    for j, label in enumerate(p['calibration']):
        action, hidden = actor(rt, train.at(spec(label)), START + NEXT_UPDATES + j)
        auxiliary = head.target_loss(head(hidden), target(label))
        ga, = torch.autograd.grad(action, hidden, retain_graph=True)
        gh, = torch.autograd.grad(auxiliary, hidden)
        check_slots(gh)
        rows.append(dict(action=float(ga.float().norm()), grasp=float(gh.float().norm()), window=spec(label)))
    assert min(min(r['action'], r['grasp']) for r in rows) > 0.
    value = p['gradient_fraction'] * median(r['action'] / r['grasp'] for r in rows)
    assert np.isfinite(value) and value > 0.
    return value, rows


def step(rt, head, opt, head_opt, item, row, weight, aligned, inspect):
    index, label = row['index'], row['label']
    assert item['split'] == 'train'
    rt.train_mode()
    opt.zero_grad(set_to_none=True)
    head_opt.zero_grad(set_to_none=True)
    action, hidden = actor(rt, item, index)
    extra = head.target_loss(head(hidden if aligned else hidden.detach()), target(label)) if label else None
    gradient = None
    if inspect and extra is not None:
        video_params = [q for q in rt.e.transformer.parameters() if q.requires_grad]
        grad_hidden, *grads = torch.autograd.grad(extra, [hidden, *video_params], retain_graph=True, allow_unused=True)
        video_norm = sum(float(g.float().square().sum()) for g in grads if g is not None)**.5
        if aligned:
            check_slots(grad_hidden)
            assert video_norm > 0.
        else:
            assert grad_hidden is None and video_norm == 0.
        gradient = dict(raw_video_LoRA_norm=video_norm, only_current_wrist_has_direct_gradient=aligned)
    action.backward(retain_graph=aligned and extra is not None)
    if extra is not None:
        assert torch.isfinite(extra)
        (weight * extra).backward()
        head_opt.step()
    video = None
    if item['future_valid'].all():
        video = rt.video_training_pass(item['current'], item['future_rgb'], 110000 + index)
        assert torch.isfinite(video)
        video.backward()
    norm = torch.nn.utils.clip_grad_norm_([v for v in rt.model.parameters() if v.requires_grad], 1.)
    assert torch.isfinite(action) and torch.isfinite(norm)
    opt.step()
    return dict(step=index+1, key=item['key'], action=float(action.detach()),
                auxiliary=float(extra.detach()) if extra is not None else None,
                video=float(video.detach()) if video is not None else None, gradient=gradient)


@torch.no_grad()
def validate(rt, head, p):
    rt.model.eval()
    val = Windows('validation')
    actions, labels = [], []
    for index in p['hold_action']:
        item = val.get(index)
        pred = normalized_actions(rt.predict_action(item['current'], 143000 + index), rt.adapter.stats)
        errors = np.abs(pred[:, :6] - item['actions'][:, :6])
        valid = item['action_mask'][:, :6].astype(bool)
        actions.append(dict(key=item['key'], mae=float(errors[valid].mean()),
                            first_four=float(errors[:4][valid[:4]].mean())))
    for j, row in enumerate(p['hold_target']):
        item = val.at(spec(row))
        h, meta = rt.action_conditioning_pass(item['current'], 144000 + j)
        assert not meta['GT_future_in_condition'] and meta['camera_order'] == ['external', 'wrist']
        logits = head(h[17])
        labels.append(dict(key=item['key'], kl=float(head.target_loss(logits, target(row))),
                           error_tokens=float((head.expected_xy(logits) - target(row)).norm() * 7)))
    assert len(actions) == 142 and len(labels) == 124 and val.coverage_report()['unique_episodes'] == 71
    return dict(actions=actions, labels=labels, mae=mean(r['mae'] for r in actions),
                first_four=mean(r['first_four'] for r in actions), kl=mean(r['kl'] for r in labels),
                target_error=mean(r['error_tokens'] for r in labels))


def run():
    device = allocation()
    assert_training_allowed()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    results = {}
    for arm in ARMS:
        (out / arm).mkdir()
        train = Windows('train')
        rt, head, opt, head_opt = initialize(out / arm, p)
        if arm == ARMS[0]:
            initial_head = tensor_digest(head)
            initial = validate(rt, head, p)
            weight, calibration = calibrate(rt, head, Windows('train'), p)
        else:
            assert tensor_digest(head) == initial_head
            assert validate(rt, head, p) == initial
        records, gradient = [], None
        for row in p['schedule'][:SMOKE_STEPS]:
            update = step(rt, head, opt, head_opt, train.at(row['window']), row, weight, arm == 'aligned', gradient is None)
            records.append(update)
            gradient = gradient or update['gradient']
            if len(records) % 16 == 0:
                write(out / f'{arm}_progress.json', dict(step=update['step'], retained_updates=records))
                print('GRASP_MAP_UPDATES', arm, update['step'], flush=True)
        summary = validate(rt, head, p)
        val_specs = [Windows('validation').spec(p['hold_action'][0])]
        roundtrip = check_resume(rt, head, opt, head_opt, train, val_specs, p)
        results[arm] = dict(updates=records, gradient=gradient, validation=summary, checkpoint_roundtrip=roundtrip,
                            train_coverage=train.coverage_report())
        del rt, head, opt, head_opt
        gc.collect()
        torch.cuda.empty_cache()
    a, b = [results[k] for k in ARMS]
    assert [r['key'] for r in a['updates']] == [r['key'] for r in b['updates']]
    assert [r['key'] for r in a['validation']['actions']] == [r['key'] for r in b['validation']['actions']]
    assert a['gradient']['raw_video_LoRA_norm'] == 0 < b['gradient']['raw_video_LoRA_norm']
    write(out / 'completed.json', dict(status='completed_matched_grasp_map_qualification', utc=now(), device=device,
          identity_sha256=p['identity_sha256'], allocated_aux_weight=weight, calibration=calibration,
          initial_head=initial_head, initial=initial, results=results, plus_frames=0, rollouts=0,
          persistent_checkpoints=0, retained_updates=SMOKE_STEPS * len(ARMS)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('freeze', 'run'))
    command = parser.parse_args().phase
    (freeze if command == 'freeze' else run)()
