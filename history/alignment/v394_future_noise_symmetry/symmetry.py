"""Keep the observed latent fixed while combining two future-noise fields."""

from hashlib import sha256
from unittest.mock import patch

import numpy as np
import torch

from v273_wrist_region_action_causality import diagnose as native
from v363_shared_noise_flow.coupled import integrate, physical, velocity


ARMS = ('antithetic_future_flow', 'independent_future_flow')
PARTNER_OFFSET = 94921


def alternative(prepared, arm, seed):
    z = prepared['z']
    if arm == 'antithetic_future_flow':
        noise = -z
    else:
        assert arm == 'independent_future_flow'
        rng = torch.Generator(device=z.device).manual_seed(seed + PARTNER_OFFSET)
        noise = torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=rng)
    return dict(prepared, z=torch.where(prepared['mask'].bool(), z, noise))


@torch.no_grad()
def memories(runtime, current, seed, arms):
    prepared = runtime.prepare_current(current, seed, 1)
    assert prepared['seed'] == seed and prepared['z'].ndim == 5

    def read(inputs):
        def recorded(observation, requested_seed, steps):
            assert observation is current and requested_seed == seed and steps == 1
            return inputs

        with patch.object(runtime, 'prepare_current', recorded):
            return native.memory(runtime, current, seed)

    positive = read(prepared)
    partners = {name: read(alternative(prepared, name, seed)) for name in arms}
    return positive, partners, prepared['seed']


@torch.no_grad()
def sample(runtime, current, seed, positive, partner=None):
    head = runtime.model.action_model
    expert = head.native
    ctx = positive[0]
    assert expert.action_horizon == 8 and expert.config.action_dim == 8 and expert.num_inference_timesteps == 4
    state = np.stack([np.sin(current.proprio), np.cos(current.proprio)], axis=-1).reshape(1, 1, -1)
    state = torch.from_numpy(state).to(device=ctx.device)

    def field(source, actions, step):
        time = int((1.0 - step / float(expert.num_inference_timesteps)) * expert.num_timestep_buckets)
        return velocity(head, positive if source == 'anchor' else partner, state, actions, time)

    with torch.random.fork_rng(devices=[ctx.device]), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        torch.manual_seed(seed + 1)
        torch.cuda.manual_seed_all(seed + 1)
        noise = torch.randn((ctx.shape[0], expert.action_horizon, expert.config.action_dim),
                            dtype=ctx.dtype, device=ctx.device)
        values = integrate(noise, expert.num_inference_timesteps, field, 0. if partner is None else .5)
    assert head._memories is None and torch.isfinite(values).all()
    return physical(values, runtime.adapter.stats)


def action(runtime, current, seed, arm):
    positive, partners, observed = memories(runtime, current, seed, (arm,))
    return sample(runtime, current, seed, positive, partners[arm]), observed


def noise_checks(runtime, current, seed):
    prepared = runtime.prepare_current(current, seed, 1)
    observed = prepared['mask'].bool().expand_as(prepared['z'])
    baseline = prepared['z']
    future = ~observed
    assert observed.any() and future.any()
    alternate = {name: alternative(prepared, name, seed) for name in ARMS}
    for state in alternate.values():
        assert torch.equal(state['z'][observed], baseline[observed])
        assert all(state[key] is prepared[key] for key in ('cond', 'mask', 'indicator', 'prompt', 'scheduler'))
    assert torch.equal(alternate[ARMS[0]]['z'][future], -baseline[future])
    assert not torch.equal(alternate[ARMS[1]]['z'][future], baseline[future])

    def digest(z):
        return sha256(z[future].float().cpu().numpy().tobytes()).hexdigest()

    hashes = {'native': digest(baseline), **{name: digest(state['z']) for name, state in alternate.items()}}
    assert len(set(hashes.values())) == 3
    return dict(seed=prepared['seed'], future_noise_sha256=hashes, observed_latent_unchanged=True)


def fixture():
    prepared = dict(mask=torch.tensor([True, False]), z=torch.tensor([12., 2.]))
    original = prepared['z'].clone()
    changed = alternative(prepared, ARMS[0], 7)
    assert changed['z'].tolist() == [12., -2.] and torch.equal(prepared['z'], original)
    assert torch.equal(alternative(changed, ARMS[0], 7)['z'], original)
    calls = []

    def vector(source, position, step):
        calls.append((source, float(position), step))
        return torch.tensor([2. if source == 'anchor' else 4.])

    answer = integrate(torch.tensor([4.]), 2, vector, .5)
    assert answer.item() == 1.
    assert calls == [('anchor', 4., 0), ('donor', 4., 0), ('anchor', 2.5, 1), ('donor', 2.5, 1)]
