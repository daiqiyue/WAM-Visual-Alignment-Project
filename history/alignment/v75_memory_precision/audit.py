import gc
import json
import os
import random
import subprocess
import traceback
import types

import numpy as np
import torch
from v33.common import ROOT, SHARED, digest, now, sha, write
from v34 import safe_storage
from v6.checkpoint import load
from v6.data import Windows
from v6.readout import LAYERS
from v67_arps.utils import fingerprint
from v72_native_anchor.core import Runtime
from v72_native_anchor.qualify import native_parity

BASE = ROOT / 'alignment/v75_memory_precision'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v75_memory_precision'


def allocation():
    job = os.environ['SLURM_JOB_ID']
    raw = subprocess.check_output(['scontrol', 'show', 'job', '-o', job], text=True)
    fields = dict(v.split('=', 1) for v in raw.split() if '=' in v)
    assert fields['Account'] == 'ece' and fields['Partition'] == 'coc-gpu' and fields['QOS'] == 'coc-ice'
    assert 'L40S' in torch.cuda.get_device_name(0) and torch.cuda.is_bf16_supported()
    return dict(job=job, hardware=torch.cuda.get_device_name(0), scheduler=raw)


def rms(tensor):
    return float(tensor.float().square().mean().sqrt())


def main():
    resources = allocation()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = json.loads((BASE / 'plan.json').read_text())
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    for relative, expected in p['sources'].items():
        assert sha(ROOT / relative) == expected, relative
    for model in p['models'].values():
        assert sha(model['checkpoint']) == model['sha256']
    out = ASSETS / 'attempt0'
    assert not out.exists(), 'Preserve evidence; no automatic retry'
    safe_storage.BASE = BASE
    safe_storage.storage_check(20_000_000)
    (out / 'model').mkdir(parents=True)
    write(BASE / 'status.json', dict(status='running', utc=now(), GPU_job=resources['job'], new_training_updates=0))
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    runtime = Runtime(out / 'model', 'future', inference=True)
    assert runtime.teacher is None
    assert fingerprint(runtime.model) == p['common_initial_trainables_sha256']
    metadata = dict(runtime.initialization)
    data = Windows('train')
    initial_parity = native_parity(runtime, data.get(p['train_indices'][0]))
    rows, observations, cases, captured = [], [], [], {}
    original_memory = runtime.memories
    hooks = []
    for i, adapter in enumerate(runtime.model.action_model.bridge.adapters):
        def capture(module, args, output, index=i):
            captured[index] = output.detach()
        hooks.append(adapter.register_forward_hook(capture))
    context = dict(record=False)

    def observed(self, features, current):
        captured.clear()
        memories = original_memory(features, current)
        if not context['record']:
            return memories
        assert set(captured) == set(range(8)) and list(LAYERS) == p['residual_source_layers']
        before_rng = torch.cuda.get_rng_state()
        base = features[17]
        assert base.dtype == torch.bfloat16 and list(base.shape) == [1, 784, 2048]
        for reader, memory in enumerate(memories):
            residual = captured[reader].to(base.dtype)
            assert torch.equal(memory, base + residual), 'Audit must observe actual post-cast addition, not an assumed tensor'
            shaped = [v.reshape(1, 2, 14, 28, 2048) for v in [base, residual, memory]]
            for time_index in range(2):
                for camera, start in [('external', 0), ('wrist', 14)]:
                    b, r, m = [v[0, time_index, :, start:start+14].float() for v in shaped]
                    assert torch.isfinite(b).all() and torch.isfinite(r).all() and torch.isfinite(m).all()
                    nz, changed = r != 0, m != b
                    row = dict(case=context['case'], train_index=context['index'], sample=context['sample'],
                        reader_index=reader, residual_source_postblock=LAYERS[reader], base_postblock=17,
                        latent_time=time_index, camera=camera, elements=b.numel(),
                        raw_RMS=rms(b), raw_median_abs=float(b.abs().median()), residual_RMS=rms(r),
                        actual_delta_RMS=rms(m-b), arithmetic_error_RMS=rms((m-b)-r),
                        FP32_add_changed_elements=int(((b+r) != b).sum()), BF16_add_changed_elements=int(changed.sum()),
                        nonzero_residual_elements=int(nz.sum()), nonzero_residual_swallowed_elements=int((nz & ~changed).sum()),
                        actual_memory_dtype=str(memory.dtype), adapter_output_dtype=str(captured[reader].dtype))
                    rows.append(row)
        assert torch.equal(before_rng, torch.cuda.get_rng_state()), 'Observer may not consume sampler randomness'
        return memories

    def base_only(self, features, current):
        return [features[17]] * 8  # Both native current/future-noise positions remain.

    observed_method = types.MethodType(observed, runtime)
    for case in p['case_order']:
        arm = 'future' if case == 'C0future' else case.replace('2500', '')
        runtime.arm, runtime.mode = arm, 'native_anchor_' + arm
        runtime.initialization = dict(metadata, arm=arm, mode=runtime.mode)
        if case != 'C0future':
            payload = load(p['models'][arm]['checkpoint'], runtime)
            assert payload['step'] == 2500 and len(payload['parameters']) == 336
            del payload
        before = fingerprint(runtime.model)
        for index in p['train_indices']:
            item = data.get(index)
            context.update(record=True, case=case, index=index, sample=item['key'])
            runtime.memories = observed_method
            with torch.no_grad():
                native = runtime.predict_action(item['current'], p['policy_seed'])
                context['record'] = False
                repeated = runtime.predict_action(item['current'], p['policy_seed'])
                assert np.array_equal(native, repeated) and native.shape == (8, 7) and np.isfinite(native).all()
                runtime.memories = types.MethodType(base_only, runtime)
                without_residuals = runtime.predict_action(item['current'], p['policy_seed'])
            if case == 'C0future':
                assert np.array_equal(native, without_residuals)
            observations.append(dict(case=case, train_index=index, sample=item['key'],
                native_repeated_physical_actions_exact=True, base_only_retains_both_native_time_slots=True,
                native_actions=native.tolist(), base_only_actions=without_residuals.tolist(),
                action_delta_RMS=float(np.mean((native-without_residuals)**2)**.5),
                action_delta_max_abs=float(np.max(np.abs(native-without_residuals)))))
            write(out / 'progress.json', dict(status='running', rows=rows, observations=observations, new_training_updates=0))
            print(case, index, observations[-1]['action_delta_RMS'], flush=True)
            gc.collect()
        assert fingerprint(runtime.model) == before
        cases.append(dict(case=case, model_weights_unchanged=True, trainable_fingerprint=before))
    for hook in hooks:
        hook.remove()
    runtime.memories = original_memory
    result = dict(status='completed', utc=now(), resources=resources, plan_sha256=p['identity_sha256'],
        native_C0_parity=initial_parity, cases=cases, observations=observations, rows=rows,
        unique_train_windows=4, runtime_policy_calls=48, native_parity_extra_video_pass=1,
        native_parity_extra_action_sampler_calls=2, new_training_updates=0, new_scored_rollouts=0,
        precision_unchanged=True, residual_gain_unchanged=True, teacher_absent=True,
        limitations='Arithmetic and fixed-observation action sensitivity on L40S, not H100 closed-loop success or proof that BF16 causes limited alignment. FP32 sum is only a numerical reference, never actor input.')
    write(out / 'GPU_completed.json', result)
    write(BASE / 'GPU_completed.json', dict(status='completed', result=str(out / 'GPU_completed.json'), sha256=sha(out / 'GPU_completed.json')))
    write(BASE / 'status.json', dict(status='completed', utc=now(), GPU_job=resources['job'], new_training_updates=0))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        write(BASE / 'GPU_failed.json', dict(status='failed', utc=now(), traceback=traceback.format_exc(), new_training_updates=0))
        raise
