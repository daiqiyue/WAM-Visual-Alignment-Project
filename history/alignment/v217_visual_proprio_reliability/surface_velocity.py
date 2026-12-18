"""Action-velocity consistency on known static patches from unmodified clean images."""

from contextlib import nullcontext

import torch

from v126_future_noise_consistency.qualify import consistency_loss

from .static_context_screen import replace_values


def decoder_velocity(runtime, memories, item, seed, mask=None):
    """Use the native training forward and capture only the flow-matching output."""
    model = runtime.model.action_model
    native = model.native
    capture, inputs = [], []
    attn = native.model.transformer_blocks[0].attn1
    decoder = native.action_decoder.register_forward_hook(lambda _m, _a, values: capture.append(values))
    encoder = native.action_encoder.register_forward_pre_hook(
        lambda _m, args: inputs.append(tuple(t.detach() for t in args)))
    keys = None
    try:
        if mask is not None:
            keys = attn.to_k.register_forward_hook(lambda _m, _a, values: values.detach())
        with torch.random.fork_rng(devices=[memories[0].device.index] if memories[0].is_cuda else []):
            torch.manual_seed(seed)
            with replace_values(runtime, mask) if mask is not None else nullcontext():
                loss = runtime.action_loss(memories, item)
    finally:
        decoder.remove()
        encoder.remove()
        if keys is not None:
            keys.remove()
    assert len(capture) == len(inputs) == 1 and model._memories is None
    assert model.routing_trace == list(range(8))
    velocity = capture[0][:, -item["actions"].shape[0]:]
    assert velocity.shape[1:] == item["actions"].shape
    return loss, velocity, inputs[0]


def surface_consistency(runtime, memories, item, seed, mask):
    assert len(memories) == 8 and mask.dtype == torch.bool and int(mask.sum()) >= 2
    with torch.no_grad():
        _, reference, noise = decoder_velocity(runtime, memories, item, seed)
    current = memories[0]
    assert tuple(current.shape[:2]) == (1, 784) and mask.shape == (784,)
    # Keep the non-selected value features numerically identical while preventing
    # gradients there. Later readers and the first reader's keys stay detached.
    first = torch.where(mask[None, :, None], current, current.detach())
    shadow_memories = [first, *(value.detach() for value in memories[1:])]
    _, shadow, shadow_noise = decoder_velocity(runtime, shadow_memories, item, seed, mask)
    assert all(torch.equal(a, b) for a, b in zip(noise, shadow_noise, strict=True))
    assert not reference.requires_grad and shadow.requires_grad
    valid = torch.as_tensor(item["action_mask"], device=current.device, dtype=torch.float32)[None]
    return consistency_loss(shadow, reference, valid), shadow, reference
