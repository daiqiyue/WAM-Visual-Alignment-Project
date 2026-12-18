"""Distill native action velocity from complete clean context to masked current latents."""

from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from v33.common import ROOT, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v216_contact_direct.live_readback import json_lines
from v331_current_spatial_edges import evaluate, train as parent


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
OUT = BASE / 'development'
ARM = 'masked_current_velocity'
PARENT_PLAN = parent.PLAN
PROOF = BASE.parent / 'v415_visual_recovery_bound/comparison.json'
FRACTION = .25
GRID = 14
PATCH = 7
SMOKE = 16
UPDATES = 5000
read = parent.read


def placement(index):
    rng = np.random.default_rng(417000 + index)
    return rng.integers(0, GRID - PATCH + 1, size=(2, 2)).tolist()


def mask_current(prepared, positions):
    """Keep native condition layout and both future noise metadata and values."""
    cond = prepared['cond']
    assert cond.ndim == 5 and cond.shape[2] >= 2
    height, total_width = cond.shape[-2:]
    assert height % GRID == 0 and total_width == 2 * height
    scale = height // GRID
    observed = torch.broadcast_to(prepared['mask'].bool(), cond.shape)
    assert bool(observed[:, :, 0].all()) and not bool(observed[:, :, 1:].any())
    masked = cond.clone()
    for camera, (row, col) in enumerate(positions):
        assert 0 <= row <= GRID - PATCH and 0 <= col <= GRID - PATCH
        left = camera * height
        original = cond[:, :, 0, :, left:left + height]
        avg = original.float().mean(dim=(-2, -1), keepdim=True).to(cond.dtype)
        r = slice(row * scale, (row + PATCH) * scale)
        c = slice(left + col * scale, left + (col + PATCH) * scale)
        masked[:, :, 0, r, c] = avg
    assert torch.equal(masked[:, :, 1:], cond[:, :, 1:])
    return dict(prepared, cond=masked)


def fixture():
    cond = torch.arange(2 * 3 * 2 * 28 * 56).reshape(2, 3, 2, 28, 56).float()
    indicator = torch.tensor([1, 0]).reshape(1, 1, 2, 1, 1)
    original = {'cond': cond, 'mask': indicator, 'z': torch.zeros_like(cond), 'seed': 7}
    snapshot = cond.clone()
    value = mask_current(original, [[0, 0], [7, 7]])
    assert all(value[k] is original[k] for k in ('mask', 'z', 'seed'))
    assert torch.equal(snapshot, original['cond'])
    support = (value['cond'] != cond).any(dim=1).sum(dim=(0, 2, 3))
    assert support.tolist() == [2 * 2 * 14 * 14, 0]
    assert placement(10003) == placement(10003) and placement(10003) != placement(10004)


def prepare():
    parent.assert_training_allowed()
    fixture()
    previous = parent.checked()
    evidence = read(PROOF)
    assert evidence['cases'] == 24 and evidence['successful']['both_64'] > evidence['successful']['both_192']
    assert len(previous['schedule']) == UPDATES
    assert len({r['window']['episode_index'] for r in previous['schedule']}) == 308
    assert all(r['window']['split'] == 'train' for r in previous['schedule'])
    available = evaluate.quota()
    estimated_bytes = 5 * previous['checkpoint']['receipt']['bytes'] + evaluate.shared.hard.LOCAL_BYTES + 50_000_000
    assert available['hard_limit_bytes'] - available['used_bytes'] >= estimated_bytes
    paths = [Path(__file__), Path(parent.__file__), Path(evaluate.__file__), PROOF, PARENT_PLAN,
             ROOT / 'alignment/v3/runtime.py', ROOT / 'phase1/vendor/DiT4DiT/DiT4DiT/model/modules/action_model/ActionDiT.py',
             *BASE.glob('*.sbatch')]
    result = {k: v for k, v in previous.items() if k not in ('identity_sha256', 'utc', 'sources', 'stage', 'coefficient')}
    result.update(utc=now(), stage='same clean full observation teacher; current latent masks in both views; velocity distillation',
                  coefficient='cap auxiliary video LoRA update at 25% of the ordinary video LoRA gradient norm',
                  auxiliary_start=3, latent_mask_tokens_per_camera=PATCH ** 2,
                  new_architecture=False, plus_training_inputs=0, matches_ordinary_optimizer=True,
                  local_storage_estimate=estimated_bytes, sources={str(path): sha(path) for path in paths})
    result['identity_sha256'] = digest(result)
    assert not PLAN.exists()
    write(PLAN, result)
    print('MASKED_CLEAN_DISTILLATION_LOCKED', result['identity_sha256'], flush=True)


def velocity(runtime, memories, item, seed):
    native = runtime.model.action_model.native
    horizon = item['actions'].shape[0]
    seen = []

    def record(_, args, output):
        assert len(args) == 1 and output.ndim == 3
        seen.append(output[:, -horizon:])

    handle = native.action_decoder.register_forward_hook(record)
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            action = runtime.action_loss(memories, item)
    finally:
        handle.remove()
    assert len(seen) == 1 and seen[0].shape[1:] == item['actions'].shape
    return action, seen[0]


@contextmanager
def masked_input(runtime, index):
    prepare_clean = runtime.prepare_current
    events = []

    def prepare(current, seed, *args, **kwargs):
        source = prepare_clean(current, seed, *args, **kwargs)
        assert source['seed'] == seed
        positions = placement(index)
        masked = mask_current(source, positions)
        changed = int((masked['cond'][:, :, 0] != source['cond'][:, :, 0]).any(dim=1).sum().item())
        assert changed > 0
        events.append(dict(positions=positions, changed_latents=changed, seed=seed, future_latent_values_preserved=True))
        return masked

    with patch.object(runtime, 'prepare_current', prepare):
        yield events
    assert len(events) == 1


def memory(runtime, current, seed):
    features, meta = runtime.action_conditioning_pass(current, seed)
    assert not meta['GT_future_in_condition'] and meta['camera_order'] == ['external', 'wrist']
    memories = runtime.memories(features, current)
    assert len(memories) == 8 and all(m.shape[1:] == (784, 2048) for m in memories)
    return features, meta, memories


def distillation(runtime, current, item, index, video_seed, action_seed, teacher):
    with masked_input(runtime, index) as trace:
        _, _, readout = memory(runtime, current, video_seed)
        _, student = velocity(runtime, readout, item, action_seed)
    support = torch.as_tensor(item['action_mask'], dtype=torch.float32, device=student.device).expand_as(student)
    loss = ((student.float() - teacher.float()).square() * support).sum() / support.sum()
    assert torch.isfinite(loss)
    return loss, trace[0]


def cap(ordinary, auxiliary):
    assert np.isfinite([ordinary, auxiliary]).all() and ordinary >= 0 and auxiliary >= 0
    return min(1., FRACTION * ordinary / auxiliary) if auxiliary else 1.


def step(runtime, optimizer, data, row, _teacher, weight, enabled, inspect=False):
    index, item = row['index'], data.at(row['window'])
    assert item['split'] == 'train' and item['key'] == row['key'] and weight == 1.
    runtime.train_mode()
    optimizer.zero_grad(set_to_none=True)
    current = item['current']
    video_seed, action_seed = 100000 + index, 500000 + index
    _, _, readout = memory(runtime, current, video_seed)
    original, pred = velocity(runtime, readout, item, action_seed)
    target = pred.detach()
    original.backward()
    del readout, pred
    video = None
    if item['future_valid'].all():
        value = runtime.video_training_pass(current, item['future_rgb'], 110000 + index)
        value.backward()
        video = float(value.detach())
        del value
    aux_value, record = None, None
    if enabled:
        params = [p for p in runtime.e.transformer.parameters() if p.requires_grad]
        aux, record = distillation(runtime, current, item, index, video_seed, action_seed, target)
        gradients = torch.autograd.grad(aux, params, allow_unused=True)
        normal, unscaled = parent.norms([p.grad for p in params]), parent.norms(gradients)
        scale = cap(normal, unscaled)
        with torch.no_grad():
            for parameter, grad in zip(params, gradients, strict=True):
                if grad is not None:
                    assert parameter.grad is not None
                    parameter.grad.add_(grad, alpha=scale)
        record.update(video_lora=unscaled * scale, raw_aux_video_lora=unscaled, ordinary_video_lora=normal, scale=scale)
        aux_value = float(aux.detach())
        if inspect:
            assert aux_value > 0 and record['video_lora'] > 0
    limit = torch.nn.utils.clip_grad_norm_([p for p in runtime.model.parameters() if p.requires_grad], 1.)
    assert torch.isfinite(limit) and torch.isfinite(original)
    optimizer.step()
    return dict(step=index + 1, key=item['key'], action=float(original.detach()), video=video,
                spatial=aux_value, gradient=record)


def validate(runtime, _teacher, plan, subset=False, action_reference=None):
    from v6.data import Windows
    from v218_proprio_memory_projection.screen import losses

    data = Windows('validation')
    runtime.model.eval()
    indices = plan['validation_indices'][::14] if subset else plan['validation_indices']
    rows = []
    with torch.no_grad():
        for offset, index in enumerate(indices):
            item = data.get(index)
            assert item['split'] == 'validation'
            current, seed = item['current'], 168000 + index
            features, meta, readout = memory(runtime, current, seed)
            if action_reference is None:
                with (patch.object(runtime, 'action_conditioning_pass', return_value=(features, meta)),
                      patch.object(runtime, 'memories', return_value=readout)):
                    mae, first = losses(runtime, runtime.predict_action(current, seed), item)
            else:
                r = action_reference[offset]
                assert r['key'] == item['key']
                mae, first = r['mae'], r['first_four']
            _, teacher = velocity(runtime, readout, item, 97000 + index)
            cost, trace = distillation(runtime, current, item, 50000 + index, seed, 97000 + index, teacher)
            rows.append(dict(index=index, key=item['key'], episode=item['episode_index'], mae=mae,
                             first_four=first, masked_velocity_mse=float(cost), **trace))
    return rows


def verify(full, smoke=None):
    slurm_done(full)
    stage = 'full' if smoke else 'smoke'
    path = BASE / f'GPU_{full}_{stage}'
    p, completion = parent.checked(), read(path / 'completed.json')
    log = path / 'updates.jsonl'
    records = json_lines(log)
    count = UPDATES if smoke else SMOKE
    assert len(records) == completion['actual_updates'] == count and completion['plan'] == p['identity_sha256']
    assert completion['restore_exact'] and completion['only_original_clean'] and completion['no_teacher_in_policy']
    assert completion['shared_writes'] == 0 and completion['trace_sha256'] == sha(log)
    point = completion['point']
    assert point['step'] == 10000 + count and sha(point['receipt']['path']) == point['receipt']['sha256']
    for i, (row, spec) in enumerate(zip(records, p['schedule'][:count], strict=True)):
        assert row['step'] == spec['index'] + 1 and row['key'] == spec['key']
        record = row['gradient']
        assert (record is None) == (i < 3)
        if record is not None:
            norm, raw, applied = (record[k] for k in ('ordinary_video_lora', 'raw_aux_video_lora', 'video_lora'))
            assert record['future_latent_values_preserved'] and record['positions'] == placement(spec['index'])
            assert record['seed'] == spec['index'] + 100000 and record['changed_latents'] > 0
            assert record['scale'] == cap(norm, raw) and applied == record['scale'] * raw
            assert 0 <= applied <= FRACTION * norm + 1e-8
    assert records[3]['gradient']['video_lora'] > 0
    if smoke:
        proof = read(BASE / 'verified_smoke.json')
        assert records[:SMOKE] == json_lines(proof['smoke_trace']) and completion['coverage']['unique_episodes'] == 308
    result = dict(utc=now(), plan=p['identity_sha256'], training_job=full, point=point,
                  only_original_clean=True, no_teacher_in_policy=True, actual_updates=count,
                  complete_restore=True, verified_auxiliary_updates=count - 3, smoke_trace=str(log),
                  sources={str(file): sha(file) for file in (log, path / 'completed.json')})
    write(BASE / ('verified.json' if smoke else 'verified_smoke.json'), result)
    print('MASKED_CLEAN_DISTILLATION_VERIFIED', stage, count, flush=True)


def launch(command, args):
    with (patch.multiple(parent, BASE=BASE, PLAN=PLAN, step=step, validate=validate,
                         teacher_model=lambda: None, calibrate=lambda *_: (1., [])),
          patch.multiple(evaluate, BASE=BASE, OUT=OUT, REGISTRY=OUT / 'registry.json', ARM=ARM, ARMS=(ARM,))):
        if command == 'score':
            assert args[0] == ARM
            return evaluate.score(int(args[1]))
        return {'fixture': fixture, 'smoke': lambda: parent.run('smoke'), 'full': lambda s: parent.run('full', s),
                'verify': verify, 'dispatch': evaluate.dispatch}[command](*args)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'fixture', 'smoke', 'full', 'verify', 'dispatch', 'score'))
    parser.add_argument('arguments', nargs='*')
    args = parser.parse_args()
    prepare() if args.stage == 'prepare' else launch(args.stage, args.arguments)
