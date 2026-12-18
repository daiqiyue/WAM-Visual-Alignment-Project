"""Known BF16 quantization and hook cleanup fixture; not a policy test."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from v89_parallel_predictive_reader.reader import ParallelPredictiveReader
from .observe import Observe


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(1)
    class Attention(nn.Module):
        def forward(self, hidden_states, encoder_hidden_states=None):
            return hidden_states
    native = nn.Module()
    native.model = nn.Module()
    native.model.config = SimpleNamespace(interleave_self_attention=True)
    native.model.transformer_blocks = nn.ModuleList([nn.Module() for _ in range(16)])
    for block in native.model.transformer_blocks:
        block.attn1 = Attention()
    reader = ParallelPredictiveReader([32] * 8, width=32, heads=4)
    reader.install(native)
    with torch.no_grad():
        for branch in reader.branches:
            branch.output.bias.fill_(1e-4)
    predictor = nn.Identity()
    expert = SimpleNamespace(native=native, reader=reader, predictor=predictor)
    q = torch.ones(1, 9, 32, dtype=torch.bfloat16)
    memory = torch.zeros(1, 784, 2048)
    states = torch.ones(1, 32, 512)
    state = torch.get_rng_state().clone()
    for mode in ('native', 'zero_response', 'zero_states', 'native'):
        with torch.no_grad(), Observe(expert, mode).installed() as capture:
            with reader.routed(predictor(states)):
                for i in range(8):
                    value = native.model.transformer_blocks[2 * i].attn1(q, encoder_hidden_states=memory)
                    assert torch.equal(value, q)
            assert len(capture.records) == 8
            assert all(r['representably_changed_elements'] == 0 for r in capture.records)
            expected = 0 if mode == 'zero_response' else q.numel()
            assert all(r['FP32_sum_of_cast_delta_changed_elements'] == expected for r in capture.records)
            assert all(r['applied_branch_RMS'] == 0 for r in capture.records) == (mode == 'zero_response')
        assert torch.equal(torch.get_rng_state(), state)
    reader.remove()
    p = Path(__file__).resolve().parent
    result = dict(status='completed_CPU_known_BF16_quantization_and_hook_cleanup_fixture',
        CPU_job=os.environ.get('SLURM_JOB_ID'), exact_observed_addition=True,
        known_small_residual_FP32_changes_BF16_does_not=True,
        zero_response_not_mislabeled_future_only=True, no_extra_RNG=True,
        hook_cleanup=True, GPU_policy_test=False, new_training_updates=0)
    (p / 'CPU_verified.json').write_text(json.dumps(result, indent=2) + '\n')
    print(result['status'])


if __name__ == '__main__':
    main()
