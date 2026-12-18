"""Observe native cross-attention updates without changing its computation."""
from contextlib import contextmanager
from dataclasses import dataclass, field
import torch

CROSS_BLOCKS = tuple(range(0, 16, 2))


@dataclass
class Readout:
    values: list = field(default_factory=list)
    blocks: list = field(default_factory=list)
    full_shapes: list = field(default_factory=list)
    action_inputs: list = field(default_factory=list)
    position_ids: list = field(default_factory=list)


@contextmanager
def capture(native):
    """One training FM call; slice the unchanged trailing eight action tokens.

    The native model prepends one state token after assigning action PE0..7.
    Observe the attention update after its configured output dropout and BEFORE
    residual add/FF. Preserve the native dropout module and its train/eval mode.
    No hook returns a replacement, draws RNG, or survives the context.
    """
    assert native.action_horizon == 8 and native.state_encoder is not None
    assert len(native.model.transformer_blocks) == 16
    assert native.model.config.interleave_self_attention
    result, handles = Readout(), []

    def action_input(module, args):
        result.action_inputs.append(tuple(x.detach().clone() for x in args))

    def positions(module, args):
        result.position_ids.append(args[0].detach().clone())

    handles.append(native.action_encoder.register_forward_pre_hook(action_input))
    handles.append(native.position_embedding.register_forward_pre_hook(positions))
    try:
        for block_id in CROSS_BLOCKS:
            block = native.model.transformer_blocks[block_id]
            observed = block.final_dropout if block.final_dropout is not None else block.attn1

            def observe(module, args, output, index=block_id):
                assert output.ndim == 3 and output.shape[1] == 9
                assert output.shape[2] == native.model.inner_dim
                result.full_shapes.append(list(output.shape))
                result.blocks.append(index)
                result.values.append(output[:, -native.action_horizon:, :])

            handles.append(observed.register_forward_hook(observe))
        yield result
        assert result.blocks == list(CROSS_BLOCKS)
        assert len(result.action_inputs) == len(result.position_ids) == 1
        assert torch.equal(result.position_ids[0], torch.arange(8, device=result.position_ids[0].device))
    finally:
        for handle in handles:
            handle.remove()


def consistency(student, clean_target):
    """Same per-token relative MSE as v8, now in actual attention-readout space."""
    assert len(student) == len(clean_target) == 8
    terms = []
    for predicted, target in zip(student, clean_target):
        assert predicted.shape == target.shape and predicted.ndim == 3 and predicted.shape[1] == 8
        target = target.detach().float()
        denominator = target.square().mean(-1).clamp_min(1e-6)
        terms.append(((predicted.float() - target).square().mean(-1) / denominator).mean())
    return torch.stack(terms).mean()


def same_action_noise(first, second):
    return len(first) == len(second) == 2 and all(torch.equal(a, b) for a, b in zip(first, second))
