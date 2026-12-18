"""Measure policy-process PyTorch peaks without changing the scoring protocol.

Qualification uses the already locked clean fixture, not a new rollout. Timing
remains the original synchronized per-chunk policy_timing.json. Peaks include
resident model/cache tensors and exclude the separate EGL renderer/non-Torch
device allocations. No training-peak claim can be made from these measurements.
"""
import os
from pathlib import Path


def score_cases(*args,fixture,contract,**kwargs):
    import hashlib
    import numpy as np
    import torch
    from v6.checkpoint import rng
    from v34.verify_training import same_values
    from v121_adapter_interpolation.evaluate_gpu import fixture_current
    from v154_wrist_metric_correspondence import compact_video
    from .common import write,sha
    assert len(args)==8 and 'after_trial' not in kwargs
    policy,cases,model,protocol,out,assets,budget,status=args
    out=Path(out);runtime=policy.runtime
    assert runtime.teacher is None and not hasattr(runtime,'fixed_reference')
    assert runtime.model.action_model._memories is None
    current=fixture_current(fixture);seed=fixture['video_seed'];before_rng=rng();before_calls=policy.calls
    first=runtime.predict_action(current,seed)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    second=runtime.predict_action(current,seed)
    np.testing.assert_array_equal(first,second)
    assert first.shape==(8,7) and np.isfinite(first).all()
    assert same_values(before_rng,rng()) and policy.calls==before_calls
    assert runtime.model.action_model._memories is None
    write(out/'inference_metrics_qualification.json',dict(
      status='completed_same_fixture_physical_actions_and_RNG_exact',GPU_job=os.environ['SLURM_JOB_ID'],
      helper_sha256=sha(__file__),physical_action_sha256=hashlib.sha256(first.tobytes()).hexdigest(),
      counter_unchanged=True,Python_NumPy_Torch_CUDA_RNG_unchanged=True,teacher_and_reference_absent=True,
      physical_shape=list(first.shape),existing_policy_replan_steps=getattr(policy,'replan_steps',None),
      scored_rollouts=0,extra_fixture_forward_calls=2,
      peak_scope='Policy process PyTorch allocations since per-trial reset; resident tensors/cache included; separate renderer/non-Torch GPU memory excluded.'))
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()

    def after_trial(destination,result):
        before=rng()
        record=dict(GPU_job=os.environ['SLURM_JOB_ID'],checkpoint_sha256=model['sha256'],
          peak_torch_allocated_bytes=int(torch.cuda.max_memory_allocated()),
          peak_torch_reserved_bytes=int(torch.cuda.max_memory_reserved()),
          end_torch_allocated_bytes=int(torch.cuda.memory_allocated()),
          end_torch_reserved_bytes=int(torch.cuda.memory_reserved()),
          GPU=torch.cuda.get_device_name(),teacher_in_inference=False,reference_in_inference=False,
          scope='Policy process, resident tensors included, separate EGL renderer and non-PyTorch allocations excluded',
          timing_source='Original policy_timing.json synchronized neural chunk latencies')
        assert 0<record['peak_torch_allocated_bytes']<=record['peak_torch_reserved_bytes']
        write(Path(destination)/'policy_memory.json',record)
        torch.cuda.reset_peak_memory_stats()
        assert same_values(before,rng()), 'Memory statistics changed policy RNG'

    return compact_video.score_cases(*args,contract=contract,after_trial=after_trial,**kwargs)
