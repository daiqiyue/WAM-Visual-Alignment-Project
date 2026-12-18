"""Read-only learned-branch use and addition precision, on fixed clean observations."""
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from v6.data import Windows
from v10.runtime import WarmRuntime
from v33.common import ROOT, allocation, digest, now, sha, write
from v34 import safe_storage
from .inference import restore
from .probe import sample
from .runtime import SOURCES

BASE = ROOT / 'alignment/v36'


def delta_digest(runtime, names):
    result = hashlib.sha256()
    parameters = dict(runtime.model.named_parameters())
    for name in names:
        if name not in parameters:
            assert name.startswith('alignment_projector.') and runtime.current_source == 'online_current'
            continue
        value = parameters[name].detach().cpu().contiguous()
        result.update(name.encode())
        result.update(value.view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def memory_metrics(raw, fused, delta):
    assert raw.shape == fused.shape == (1, 784, 2048)
    assert raw.dtype == fused.dtype == delta.dtype == torch.bfloat16
    original = raw[:, :392]
    actual = fused[:, :392]
    wide = original.float() + delta.float()
    actual_changed = actual != original
    fp32_changed = wide != original.float()
    count32 = int(fp32_changed.sum())
    hidden = int((fp32_changed & ~actual_changed).sum())
    assert not bool((actual_changed & ~fp32_changed).any())
    assert torch.equal(raw[:, 392:], fused[:, 392:])
    return dict(raw_current_RMS=float(original.float().square().mean().sqrt()),
        preaddition_delta_RMS=float(delta.float().square().mean().sqrt()),
        actual_postaddition_change_RMS=float((actual.float() - original.float()).square().mean().sqrt()),
        elements=original.numel(), nonzero_delta_elements=int((delta != 0).sum()),
        FP32_changed_elements=count32, BF16_changed_elements=int(actual_changed.sum()),
        addition_hidden_elements=hidden,
        addition_hidden_fraction_of_FP32_changes=hidden / count32 if count32 else None,
        BF16_vs_FP32_addition_error_RMS=float((actual.float() - wide).square().mean().sqrt()),
        future_memory_bitwise_unchanged=True)


@torch.no_grad()
def main():
    allocation()
    plan = json.loads((BASE / 'readout_use_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for relative, expected in plan['sources'].items():
        assert sha(ROOT / relative) == expected, relative
    safe_storage.BASE = BASE
    safe_storage.storage_check(10_000_000)
    out = BASE / 'readout_use_attempt0'
    out.mkdir(exist_ok=False)
    write(out / 'plan.json', plan)
    for relative in plan['sources']:
        target = out / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    status = dict(status='running', utc=now(), job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'], optimizer_updates=0, rollouts=0, sources={})
    write(out / 'status.json', status)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    data = Windows('validation')
    started = time.monotonic()
    try:
        for source in SOURCES:
            model = plan['models'][source]
            assert sha(model['checkpoint']) == model['sha256']
            payload = torch.load(model['checkpoint'], map_location='cpu', weights_only=False)
            names = list(payload['parameters'])
            assert payload['step'] == 2000
            del payload
            directory = out / source
            directory.mkdir()
            runtime, contract = restore(directory, source, model['checkpoint'], 2000)
            before = delta_digest(runtime, names)
            observations = []
            for index, expected in zip(plan['validation_indices'], plan['validation_specs']):
                assert data.spec(index) == expected
                item = data.get(index)
                current = item['current']
                seed = 910000 + index
                features, mapping = runtime.action_conditioning_pass(current, seed)
                assert not mapping['GT_future_in_condition']
                raw = WarmRuntime.memories(runtime, features, current)
                cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
                semantic = runtime.current_semantics(features, current)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    delta = runtime.model.current_semantic_readout.layers(semantic.float())
                    fused = runtime.model.current_semantic_readout(raw, semantic)
                assert torch.equal(cpu_rng, torch.get_rng_state())
                assert torch.equal(gpu_rng, torch.cuda.get_rng_state())
                native_action = sample(runtime, raw, current, seed)
                fused_action = sample(runtime, fused, current, seed)
                assert np.isfinite(native_action).all() and np.isfinite(fused_action).all()
                if index == plan['validation_indices'][0]:
                    actual = runtime.predict_action(current, seed)
                    assert np.array_equal(actual, fused_action), 'Diagnostic differs from actual policy path'
                difference = np.abs(fused_action - native_action)
                row = dict(source=source, validation_index=index, task_index=item['task_index'],
                    episode_index=item['episode_index'], sample=item['key'], action_seed=seed + 1,
                    semantic_detached=not semantic.requires_grad,
                    action_changed_coordinates=int(np.count_nonzero(difference)),
                    action_total_coordinates=difference.size,
                    physical_action_max_difference=float(difference.max()),
                    gripper_commands_changed=int(np.count_nonzero(fused_action[:, 6] != native_action[:, 6])),
                    position_action_max_difference=float(difference[:, :3].max()),
                    rotation_action_max_difference=float(difference[:, 3:6].max()),
                    actual_policy_path_exact_on_first_window=True if index == plan['validation_indices'][0] else None,
                    memory=[memory_metrics(a, b, delta) for a, b in zip(raw, fused)])
                observations.append(row)
                with (directory / 'observations.jsonl').open('a') as stream:
                    stream.write(json.dumps(row) + '\n')
                print(json.dumps(dict(source=source, observations=len(observations),
                    changed_coordinates=row['action_changed_coordinates'])), flush=True)
                del features, raw, fused, semantic, delta
            assert len(observations) == 20
            assert len({r['episode_index'] for r in observations}) == 20
            assert len({r['task_index'] for r in observations}) == 10
            assert delta_digest(runtime, names) == before
            status['sources'][source] = dict(**contract, observations=20,
                independent_validation_episodes=len({r['episode_index'] for r in observations}),
                tasks=len({r['task_index'] for r in observations}), retained_loaded_delta_parameters_unchanged=True,
                delta_parameter_sha256=before,
                windows_with_any_action_change=sum(r['action_changed_coordinates'] > 0 for r in observations),
                windows_with_gripper_change=sum(r['gripper_commands_changed'] > 0 for r in observations),
                median_physical_max_difference=float(np.median([r['physical_action_max_difference'] for r in observations])),
                median_BF16_changed_fraction=float(np.median([m['BF16_changed_elements'] / m['elements']
                    for r in observations for m in r['memory']])),
                median_addition_hidden_fraction=float(np.median([m['addition_hidden_fraction_of_FP32_changes']
                    for r in observations for m in r['memory'] if m['addition_hidden_fraction_of_FP32_changes'] is not None])))
            write(out / 'status.json', status)
            del runtime
            gc.collect()
            torch.cuda.empty_cache()
        status.update(status='completed', finished_utc=now(), elapsed_seconds=time.monotonic() - started,
            comparison='same trained checkpoint, same clean observation and noise, with/without current semantic branch; not C0 baseline',
            precision_scope='same already-BF16 delta; isolates final addition rounding, not an FP32 model or alternate inference policy',
            interpretation='action changes and rounding fractions do not establish closed-loop benefit or a numerical failure cause')
        write(BASE / 'readout_use_result.json', status)
    except Exception:
        import traceback
        status.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        write(out / 'status.json', status)


if __name__ == '__main__':
    main()
