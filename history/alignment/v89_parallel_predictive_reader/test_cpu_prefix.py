"""Real vendor transformer blocks at small width; no C0/GPU/policy training."""
import hashlib
import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from .reader import ParallelPredictiveReader, StateResponse

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parent / 'execution_native_prefix_v2'


def digest(module):
    h = hashlib.sha256()
    for name, value in module.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(4)
    sys.path.insert(0, str(ROOT / 'phase1/vendor/DiT4DiT'))
    from DiT4DiT.model.modules.action_model.flow_matching_head.cross_attention_dit import BasicTransformerBlock
    torch.manual_seed(89000)
    class NativeFixture(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.config = SimpleNamespace(interleave_self_attention=True)
            self.model.transformer_blocks = nn.ModuleList([
                BasicTransformerBlock(32, 4, 8, cross_attention_dim=2048 if i % 2 == 0 else None,
                    dropout=.2, final_dropout=True, positional_embeddings='sinusoidal',
                    num_positional_embeddings=64, norm_type='layer_norm') for i in range(16)])
        def forward(self, query, memory):
            for i, block in enumerate(self.model.transformer_blocks):
                query = block(query, encoder_hidden_states=memory if i % 2 == 0 else None)
            return query
    native = NativeFixture().eval()
    reader = ParallelPredictiveReader([32] * 8, width=32, heads=4)
    before = digest(native)
    q, memory = torch.randn(2, 9, 32), torch.randn(2, 784, 2048)
    states = torch.randn(2, 32, 512, requires_grad=True)
    rng = torch.get_rng_state().clone()
    plain = native(q, memory)
    reader.install(native)
    inactive = native(q, memory)
    with reader.routed(states):
        zero = native(q, memory)
    assert torch.equal(plain, inactive) and torch.equal(plain, zero)
    assert plain.detach().view(torch.uint8).equal(zero.detach().view(torch.uint8))
    assert torch.equal(rng, torch.get_rng_state())
    assert [r['reader'] for r in reader.trace] == list(range(8))
    assert all(r['query_length'] == 9 and r['native_memory_tokens'] == 784 for r in reader.trace)
    zero.square().mean().backward()
    assert all(float(b.output.weight.grad.norm()) > 0 for b in reader.branches)
    # Zero output initialization intentionally blocks action->state gradient at step0.
    assert states.grad is not None and not bool(states.grad.count_nonzero())
    with torch.no_grad():
        for b in reader.branches:
            b.output.weight.copy_(torch.linspace(-.01, .01, b.output.weight.numel()).reshape_as(b.output.weight))
    states.grad = None
    with reader.routed(states):
        nonzero = native(q, memory)
    nonzero.square().mean().backward()
    assert torch.isfinite(states.grad).all() and float(states.grad.norm()) > 0
    assert not torch.equal(plain, nonzero) and digest(native) == before
    stream = io.BytesIO()
    torch.save(reader.state_dict(), stream)
    stream.seek(0)
    restored = ParallelPredictiveReader([32] * 8, width=32, heads=4)
    restored.load_state_dict(torch.load(stream, weights_only=True), strict=True)
    # Match native whole-batch repeat order for training B>1, not interleave order.
    branch = reader.branches[0]
    actual = branch(q.repeat(4, 1, 1), states)
    expected = branch(q, states).repeat(4, 1, 1)
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-5)
    assert torch.equal(restored.branches[0](q, states), branch(q, states))
    try:
        with reader.routed(states):
            raise RuntimeError('scope cleanup fixture')
    except RuntimeError:
        pass
    assert reader._states is None
    # Both the base and residual share native final dropout; no new dropout RNG.
    for b in reader.branches:
        nn.init.zeros_(b.output.weight);nn.init.zeros_(b.output.bias)
    native.train()
    saved = torch.get_rng_state().clone()
    off = native(q, memory)
    rng_off = torch.get_rng_state().clone()
    torch.set_rng_state(saved)
    with reader.routed(states):
        on = native(q, memory)
    assert torch.equal(off, on) and torch.equal(rng_off, torch.get_rng_state())
    reader.remove()
    assert reader._states is None and not reader._handles and digest(native) == before
    result = dict(status='completed_CPU_vendor_block_fixture', CPU_job=os.environ.get('SLURM_JOB_ID'),
        native784_memory_preserved=True, zero_output_bitwise_equal=True, no_extra_RNG_consumption=True,
        all8_routes_query_length9_unchanged=True, native_weights_unchanged=True,
        all8_zero_initial_output_projections_have_action_gradient=True,
        zero_initial_state_action_gradient_is_expected_zero=True,
        nonzero_fixture_state_action_gradient_finite_positive=True,
        whole_batch_repeat_order_checked=True, adapter_serialization_exact=True,
        exception_scope_cleanup=True, train_dropout_output_and_RNG_exact=True,
        optimizer_updates=0, new_rollouts=0, pretrained_C0_loaded=False,
        full_native_sampler_tested=False, GPU_test='not run', limits='Small-width actual vendor blocks; not a trained policy or full-C0 parity proof')
    (BASE / 'CPU_completed.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
