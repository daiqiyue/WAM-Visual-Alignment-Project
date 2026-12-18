"""Read-only current-feature routing, native parity, gradients and incremental cost."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from v6.data import Windows
from v33.common import ROOT, SHARED, allocation, digest, now, sha, write
from v34 import safe_storage
from .readout import CurrentSemanticReadout
from .runtime import Runtime, SOURCES

BASE = ROOT / 'alignment/v36'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v36_current_semantic_readout'


def parameter_digest(runtime):
    result = hashlib.sha256()
    for name, value in runtime.model.named_parameters():
        if value.requires_grad:
            result.update(name.encode())
            result.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def sample(runtime, memories, current, seed):
    state = np.stack([np.sin(current.proprio), np.cos(current.proprio)], axis=-1).reshape(1, 1, -1)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed + 1)
        torch.cuda.manual_seed_all(seed + 1)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            normalized = runtime.model.action_model.predict_action(memories, torch.from_numpy(state).cuda().float())
    normalized = normalized[0, :, :7].float().cpu().numpy()
    normalized = np.clip(normalized, -1, 1)
    normalized[:, 6] = np.where(normalized[:, 6] < .5, 0, 1)
    lo, hi = np.array(runtime.adapter.stats['min']), np.array(runtime.adapter.stats['max'])
    return np.where(runtime.adapter.stats.get('mask', np.ones_like(lo, dtype=bool)),
                    .5 * (normalized + 1) * (hi - lo) + lo, normalized)


def action_loss(runtime, memories, item, seed):
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        return runtime.action_loss(memories, item)


def main():
    allocation()
    plan = json.loads((BASE / 'probe_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected, path
    safe_storage.BASE = BASE
    safe_storage.storage_check(100_000_000)
    out = BASE / 'outputs/probe_attempt0'
    out.mkdir(parents=True, exist_ok=False)
    assets = ASSETS / 'probe_attempt0'
    assets.mkdir(parents=True, exist_ok=False)
    for path in plan['sources']:
        target = out / 'source_snapshot' / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, target)
    write(out / 'plan.json', plan)
    status = dict(status='running', utc=now(), job=os.environ['SLURM_JOB_ID'],
        optimizer_updates=0, rollouts=0, windows_completed=0, observations=0,
        plan_sha256=plan['identity_sha256'])
    write(out / 'status.json', status)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    started = time.monotonic()
    runtime = Runtime(out, 'online_current', seed=0, inference=True)
    assert runtime.initialization['C0'] == plan['C0']
    assert runtime.initialization['initial_action_and_bridge_sha256'] == plan['original_action_and_bridge_sha256']
    assert runtime.teacher is None and runtime.online_encoder is not None
    assert not any(p.requires_grad for p in runtime.online_encoder.model.parameters())
    before = parameter_digest(runtime)
    data = Windows('train')
    observations = []
    for index, spec in zip(plan['training_indices'], plan['training_specs']):
        assert data.spec(index) == spec
        item = data.get(index)
        seed = 100000 + index
        runtime.model.eval()
        runtime.current_source = 'native_probe'
        features, mapping = runtime.action_conditioning_pass(item['current'], seed)
        assert not mapping['GT_future_in_condition']
        raw = [m.detach() for m in runtime.memories(features, item['current'])]
        native_actions = sample(runtime, raw, item['current'], seed)
        if index == plan['training_indices'][0]:
            assert np.array_equal(native_actions, runtime.predict_action(item['current'], seed))
        for source in SOURCES:
            runtime.current_source = source
            cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
            torch.cuda.synchronize()
            tick = time.monotonic()
            semantic = runtime.current_semantics(features, item['current'])
            torch.cuda.synchronize()
            source_seconds = time.monotonic() - tick
            assert semantic.shape == (1, 392, 768) and not semantic.requires_grad
            assert torch.equal(cpu_rng, torch.get_rng_state())
            assert torch.equal(cuda_rng, torch.cuda.get_rng_state())
            with torch.autocast('cuda', dtype=torch.bfloat16):
                memories = runtime.model.current_semantic_readout(raw, semantic)
            assert all(torch.equal(a, b) for a, b in zip(raw, memories))
            assert all(torch.equal(a[:, 392:], b[:, 392:]) for a, b in zip(raw, memories))
            actions = sample(runtime, memories, item['current'], seed)
            assert np.array_equal(actions, native_actions)
            if index == plan['training_indices'][0]:
                assert np.array_equal(actions, runtime.predict_action(item['current'], seed))
            runtime.model.action_model.train()
            with torch.no_grad():
                native_loss = action_loss(runtime, raw, item, 500000 + index)
            loss = action_loss(runtime, memories, item, 500000 + index)
            assert torch.equal(loss.detach(), native_loss)
            variables = list(runtime.model.current_semantic_readout.parameters())
            gradients = torch.autograd.grad(loss, variables, allow_unused=False)
            assert all(torch.isfinite(g).all() for g in gradients)
            output_gradient_norm = float(gradients[-2].norm())
            assert output_gradient_norm > 0
            assert all(p.grad is None for p in runtime.model.parameters())
            row = dict(index=index, sample=item['key'], episode_index=item['episode_index'],
                task_index=item['task_index'], source=source,
                semantic_RMS=float(semantic.square().mean().sqrt()), source_seconds=source_seconds,
                current_memory_exact_at_C0=True, future_memory_unchanged=True,
                native_physical_actions_exact=True, native_action_loss_exact=True,
                source_draws_no_rng=True, readout_output_gradient_norm=output_gradient_norm,
                teacher_frozen=True, action_loss=float(loss.detach()), mapping=mapping)
            observations.append(row)
            with (out / 'observations.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            runtime.model.eval()
            status['observations'] += 1
            del memories, semantic, loss, gradients
        status['windows_completed'] += 1
        write(out / 'status.json', status)
        print(json.dumps(dict(index=index, windows=status['windows_completed'])), flush=True)
        del features, raw
    assert parameter_digest(runtime) == before
    checkpoint = assets / 'zero_initialized_readout.pt'
    torch.save(runtime.model.current_semantic_readout.state_dict(), checkpoint)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        restored = CurrentSemanticReadout().cuda()
    restored.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    assert all(torch.equal(a, b) for a, b in zip(restored.parameters(), runtime.model.current_semantic_readout.parameters()))
    timing = {}
    for source in SOURCES:
        seconds = [r['source_seconds'] for r in observations if r['source'] == source]
        timing[source] = dict(median_seconds=float(np.median(seconds)), p95_seconds=float(np.percentile(seconds, 95)),
            samples=len(seconds), scope='current source extraction only; not end-to-end policy latency')
    status.update(status='completed', finished_utc=now(), elapsed_seconds=time.monotonic() - started,
        trainable_parameters_unchanged=True, parameter_sha256=before,
        readout_only_strict_restore=True, full_training_checkpoint_restore='not run',
        timing=timing, all_native_action_and_loss_checks_passed=True,
        independent_training_episodes=len(data.episodes_used), unique_windows=len(data.coverage),
        no_new_teacher_assets=True, online_teacher_cost_required_for_online_source=True,
        readout_checkpoint=str(checkpoint), readout_checkpoint_sha256=sha(checkpoint))
    write(out / 'status.json', status)
    write(BASE / 'probe_result.json', status)
    print(json.dumps(status), flush=True)


if __name__ == '__main__':
    main()
