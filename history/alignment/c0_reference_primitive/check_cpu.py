"""Actual CPU-only alias, RNG, gradient and exception qualification on a toy.

This creates no Cosmos/policy/teacher, no dataset, and no GPU allocation.
"""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from reference import FrozenParameterReference, preserve_rng

HERE = Path(__file__).resolve().parent


class LoRA(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(8, 8), requires_grad=False)
        self.lora_A = nn.Parameter(torch.randn(2, 8) * .01)
        self.lora_B = nn.Parameter(torch.randn(8, 2) * .01)

    def forward(self, x):
        return x @ (self.weight + self.lora_B @ self.lora_A).T


class AliasForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.policy = nn.Module()
        self.policy.video = LoRA()
        self.policy.bridge = nn.Linear(8, 8)
        self.policy.action = nn.Linear(8, 7)
        self.policy.dropout = nn.Dropout(.25)
        self.policy.register_buffer('counter', torch.zeros((), dtype=torch.int64))
        # Mimic methods using a runtime alias rather than self.policy.forward.
        self.runtime = SimpleNamespace(model=self.policy, extractor=self.policy.video)

    def forward(self, x, fail=False):
        random.random(); np.random.random()
        self.runtime.model.counter.add_(1)
        h = self.runtime.extractor(x)
        h = self.runtime.model.dropout(self.runtime.model.bridge(h))
        result = self.runtime.model.action(h)
        if fail:
            raise RuntimeError('intentional reference failure')
        return result


def state(module):
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def rng_state():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state())


def rng_same(a, b):
    return a[0] == b[0] and a[1][0] == b[1][0] and np.array_equal(a[1][1], b[1][1]) and a[1][2:] == b[1][2:] and torch.equal(a[2], b[2])


def main():
    assert os.environ.get('SLURM_JOB_PARTITION') == 'ice-cpu'
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(2)
    torch.manual_seed(23017); np.random.seed(23017); random.seed(23017)
    model = AliasForward().train(); initial = deepcopy(model)
    x = torch.randn(3, 8); target = torch.randn(3, 7)
    ref = FrozenParameterReference(model, devices=())
    ids = {k: id(v) for k, v in model.named_parameters()}
    before, random_before = state(model), rng_state()
    with preserve_rng(()), torch.no_grad(): expected = deepcopy(initial)(x)
    output = ref(x)
    assert torch.equal(output, expected) and not output.requires_grad
    assert same(before, state(model)) and rng_same(random_before, rng_state())
    assert ids == {k: id(v) for k, v in model.named_parameters()}
    optimizer = torch.optim.SGD([v for v in model.parameters() if v.requires_grad], lr=.001, momentum=.9)
    optimizer.zero_grad(set_to_none=True)
    (model(x)-target).square().mean().backward(); optimizer.step()
    assert not same(before, state(model))
    after_update = state(model)
    with preserve_rng(()), torch.no_grad(): expected = deepcopy(initial)(x)
    assert torch.equal(ref(x), expected) and same(after_update, state(model))
    assert all(v.grad is None and not v.requires_grad for v in ref.parameters.values())
    # A zero-weight reference must leave the ordinary gradient/update exact.
    control = deepcopy(model)
    second = torch.optim.SGD([v for v in control.parameters() if v.requires_grad], lr=.001, momentum=.9)
    second.load_state_dict(deepcopy(optimizer.state_dict()))
    optimizer.zero_grad(set_to_none=True); second.zero_grad(set_to_none=True)
    with preserve_rng(()):
        ref(x)
        loss = (model(x)-target).square().mean()
        loss.backward()
    with preserve_rng(()): (control(x)-target).square().mean().backward()
    for (_, a), (_, b) in zip(model.named_parameters(), control.named_parameters(), strict=True):
        assert (a.grad is None) == (b.grad is None)
        if a.grad is not None: assert torch.equal(a.grad, b.grad)
    optimizer.step(); second.step(); assert same(state(model), state(control))
    # Reference exceptions must also restore state and global sampling streams.
    before, random_before = state(model), rng_state()
    grads = {k: v.grad.clone() for k, v in model.named_parameters() if v.grad is not None}
    try:
        ref(x, fail=True)
    except RuntimeError as error:
        assert str(error) == 'intentional reference failure'
    else:
        raise AssertionError('Expected synthetic failure')
    assert same(before, state(model)) and rng_same(random_before, rng_state())
    assert all(torch.equal(v.grad, grads[k]) for k, v in model.named_parameters() if k in grads)
    assert ids == {k: id(v) for k, v in model.named_parameters()}
    out = HERE / ('CPU_' + os.environ['SLURM_JOB_ID']); out.mkdir()
    result = dict(completed_utc=datetime.now(timezone.utc).isoformat(), CPU_job=os.environ['SLURM_JOB_ID'],
        torch_version=torch.__version__, independent_initial_copy_output_exact=True,
        fixed_reference_after_student_update=True, parameter_ids_and_buffers_unchanged=True,
        student_gradients_unchanged_by_reference=True, zero_weight_gradient_and_SGD_update_exact=True,
        Python_NumPy_Torch_RNG_preserved=True, exception_path_unchanged=True,
        registered_model_and_runtime_alias_equivalence=True, synthetic_optimizer_steps=3,
        policy_optimizer_steps=0, Cosmos_or_visual_teacher_models_loaded=0, GPU_calls=0,
        new_rollouts=0, Shared_writes=0, actual_Cosmos_GPU_qualification='not run',
        source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                       [HERE/'reference.py', Path(__file__), HERE/'CPU.sbatch']})
    (out/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__': main()
