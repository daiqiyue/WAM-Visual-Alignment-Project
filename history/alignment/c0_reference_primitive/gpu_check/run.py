"""Actual Cosmos qualification of a functional frozen common-initialization reference."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from c0_reference_primitive.reference import FrozenParameterReference

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / 'alignment/native_kv_weight_followup'


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.partial-' + str(os.getpid()))
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    os.replace(temporary, path)


def tensor_hash(values):
    h = hashlib.sha256()
    for name, value in values:
        h.update(name.encode()); h.update(str((value.dtype, tuple(value.shape))).encode())
        h.update(value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


class ForbiddenFutureRGB:
    def __array__(self, *a, **k): raise AssertionError('New action reference accessed future RGB')
    def __getitem__(self, key): raise AssertionError('New action reference accessed future RGB')
    def __getattr__(self, key): raise AssertionError('New action reference accessed future RGB')
    def __iter__(self): raise AssertionError('New action reference accessed future RGB')


class ActionVelocity(nn.Module):
    def __init__(self, runtime):
        super().__init__()
        self.policy = runtime.model
        self.runtime = runtime

    def forward(self, item, index):
        from native_kv_weight_followup.update import action_seed, action_and_alignment
        rt = self.runtime
        features, mapping = rt.action_conditioning_pass(item['current'], 100000 + index)
        assert not mapping['GT_future_in_condition']
        assert mapping['camera_order'] == ['external', 'wrist']
        assert features[17].shape == (1, 784, 2048)
        memories = rt.memories(features, item['current'])
        captured = []
        hook = rt.model.action_model.native.action_decoder.register_forward_hook(
            lambda module, args, output: captured.append(output))
        try:
            with action_seed(index): loss, auxiliary = action_and_alignment(rt, memories, item, None)
        finally:
            hook.remove()
        assert auxiliary is None and len(captured) == 1
        assert rt.model.action_model._memories is None
        assert rt.model.action_model.routing_trace == list(range(8))
        velocity = captured[0][:, -len(item['actions']):]
        repeats = int(rt.adapter.config.trainer.repeated_diffusion_steps)
        assert repeats == 4, 'Preserve the original four action-training diffusion draws'
        assert velocity.shape == (repeats, *item['actions'].shape)
        assert torch.isfinite(loss) and torch.isfinite(velocity).all()
        return loss, velocity


def run(out, plan):
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    from v33 import common
    allocation = live_allocation()
    with patch.object(common, 'allocation', live_allocation):
        from native_kv_weight_followup.segments import checked
        from native_kv_weight_followup.training import restore
        from native_kv_weight_followup.state_digest import digest_state
        from v6.data import Windows
        from v6.checkpoint import rng
        from v34.verify_training import same_values
        from v67_arps.utils import fingerprint
        from v83_policy_head_integration.checkpoint import named_trainables
        from v92_checkpoint_io.checkpoint import load
        p = checked()
        torch.set_num_threads(8); torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        assert 'H100' in torch.cuda.get_device_name().upper()
        write(out / 'status.json', dict(status='running', phase='restoring_common_C0', allocation=allocation))
        runtime, opt = restore(out / 'runtime', p)
        assert int(runtime.adapter.config.trainer.repeated_diffusion_steps) == plan['native_action_training_repeats']
        runtime.model.eval()
        wrapper = ActionVelocity(runtime)
        reference = FrozenParameterReference(wrapper, devices=(torch.cuda.current_device(),))
        assert len(reference.parameters) == plan['expected_trainable_tensors']
        assert reference.parameter_elements == plan['expected_trainable_elements']
        ids = {k: id(v) for k, v in named_trainables(runtime).items()}
        frozen_before = tensor_hash((k, v) for k, v in runtime.model.named_parameters() if not v.requires_grad)
        data = Windows('validation'); common_velocity = {}; common_loss = {}; rows = []
        torch.cuda.reset_peak_memory_stats()
        for point in plan['points']:
            payload = load(point['receipt'], runtime, read(point['checkpoint_plan']), opt)
            assert payload['step'] == point['step']; del payload
            runtime.model.eval()
            assert runtime.teacher is None and fingerprint(runtime.model) == point['fingerprint']
            optimizer_before = digest_state(opt.state_dict())
            for index in plan['validation_indices']:
                item = data.get(index); expected = point['expected_validation'][str(index)]
                assert item['split'] == 'validation' and item['key'] == expected['key']
                assert item['episode_index'] == expected['episode']
                with torch.no_grad():
                    torch.cuda.synchronize(); start = perf_counter()
                    loss, velocity = wrapper(item, index)
                    torch.cuda.synchronize(); ordinary_seconds = perf_counter() - start
                assert float(loss) == expected['action_fm'], (point['label'], index, float(loss), expected['action_fm'])
                if point['label'] == 'common_10k':
                    common_velocity[index] = velocity.detach().cpu().clone()
                    common_loss[index] = float(loss)
                before = rng(); buffers_before = tensor_hash(runtime.model.named_buffers())
                parameters_before = fingerprint(runtime.model)
                torch.cuda.synchronize(); start = perf_counter()
                ref_loss, ref_velocity = reference(item, index)
                torch.cuda.synchronize(); reference_seconds = perf_counter() - start
                assert not ref_loss.requires_grad and not ref_velocity.requires_grad
                assert same_values(before, rng()), 'Reference changed policy global RNG'
                assert tensor_hash(runtime.model.named_buffers()) == buffers_before
                assert fingerprint(runtime.model) == parameters_before == point['fingerprint']
                assert ids == {k: id(v) for k, v in named_trainables(runtime).items()}
                assert float(ref_loss) == common_loss[index]
                assert torch.equal(ref_velocity.detach().cpu(), common_velocity[index]), (point['label'], index, 'C0 reference mismatch')
                delta = velocity.float() - ref_velocity.float()
                tripwire = None
                if index == plan['validation_indices'][0] and point['label'] in plan['future_RGB_tripwire_points']:
                    poisoned = dict(item, future_rgb=ForbiddenFutureRGB(), future_valid=np.logical_not(item['future_valid']))
                    poisoned_loss, poisoned_velocity = reference(poisoned, index)
                    assert float(poisoned_loss) == common_loss[index]
                    assert torch.equal(poisoned_velocity.detach().cpu(), common_velocity[index])
                    tripwire = True
                row = dict(point=point['label'], index=index, key=item['key'], episode=item['episode_index'],
                           exact_archived_action_FM=True, exact_fixed_C0_reference=True,
                           action_fm=float(loss), C0_action_fm=float(ref_loss),
                           velocity_MSE_to_C0=float(delta.square().mean()), velocity_MAE_to_C0=float(delta.abs().mean()),
                           ordinary_no_grad_forward_seconds=ordinary_seconds, reference_forward_seconds=reference_seconds,
                           reference_velocity_sha256=tensor_hash([('velocity', ref_velocity)]), future_RGB_tripwire=tripwire)
                rows.append(row)
                write(out / 'status.json', dict(status='running', phase='fixed_clean_reference_checks',
                                               completed_measurements=len(rows), expected_measurements=80,
                                               current_point=point['label'], last_index=index))
                with (out / 'measurements.jsonl').open('a') as stream: stream.write(json.dumps(row) + '\n')
                del loss, velocity, ref_loss, ref_velocity, delta
            assert digest_state(opt.state_dict()) == optimizer_before, 'Reference modified restored optimizer'
            assert fingerprint(runtime.model) == point['fingerprint']
        assert len(rows) == 80 and len(common_velocity) == 20
        assert tensor_hash((k, v) for k, v in runtime.model.named_parameters() if not v.requires_grad) == frozen_before
        result = dict(status='completed_actual_Cosmos_reference_qualification', GPU_job=os.environ['SLURM_JOB_ID'],
            completed_utc=datetime.now(timezone.utc).isoformat(), plan_sha256=sha(HERE / 'plan.json'), allocation=allocation,
            points=4, clean_windows_per_point=20, independent_validation_episodes=10,
            native_action_training_repeats=4, velocity_shape=[4, 8, 7],
            ordinary_archived_action_FM_exact=80, fixed_C0_reference_exact=80,
            FP32_trainable_tensors=336, FP32_trainable_elements=reference.parameter_elements,
            reference_snapshot_rebuilt_after_endpoint_load=False, student_parameters_and_registered_buffers_preserved=True,
            registered_frozen_base_parameters_unchanged=True, restored_optimizer_state_unchanged=True,
            Python_NumPy_Torch_CUDA_global_RNG_preserved=True, two_future_RGB_tripwires_passed=True,
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(), peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),
            optimizer_steps_performed=0, autograd_backward_calls=0, scored_rollouts=0, new_Shared_assets=0,
            actual_new_method_training='not run', actual_full_AdamW_next_update='not run',
            actual_new_policy_closed_loop='not run', rows=rows,
            scope='Fixed-state flow-velocity reference qualification. No control gain or full training-resume claim. FM inputs retain the original noised demonstration actions; true future RGB is not read by the new reference forward.')
        write(out / 'completed.json', result)
        write(out / 'status.json', dict(status='completed', phase='fixed_reference_GPU_qualified', measurements=80,
                                       policy_optimizer_updates=0, scored_rollouts=0))
        print('ACTUAL_COSMOS_FIXED_C0_REFERENCE_QUALIFIED', str(out), flush=True)


def main():
    assert os.environ.get('SLURM_JOB_ID', '').isdecimal()
    plan = read(HERE / 'plan.json')
    assert all(sha(path) == expected for path, expected in plan['sources'].items())
    out = HERE / ('GPU_' + os.environ['SLURM_JOB_ID']); out.mkdir()
    (out / 'source_at_execution.py').write_bytes(Path(__file__).read_bytes())
    try:
        run(out, plan)
    except BaseException as error:
        import traceback
        write(out / 'failed.json', dict(status='failed', type=type(error).__name__, message=str(error),
                                        traceback=traceback.format_exc(), optimizer_steps_performed=0,
                                        scored_rollouts=0, new_Shared_assets=0))
        raise


if __name__ == '__main__': main()
