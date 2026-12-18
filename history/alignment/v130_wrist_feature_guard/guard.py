"""Clean-calibrated robust bounds for each native wrist feature location."""

from dataclasses import dataclass

import torch


QUANTILE = .985
MAX_SHRINK = .30


def wrist(memory):
    assert memory.ndim == 3 and memory.shape[1] == 784
    return memory.reshape(memory.shape[0], 2, 14, 28, memory.shape[-1])[:, :, :, 14:]


def lower_median(value):
    # CUDA's median(dim=...) returns indices and is disallowed in deterministic mode.
    middle = (value.shape[-1] - 1) // 2
    return value.sort(dim=-1).values[..., middle:middle+1]


class Moments:
    def __init__(self):
        self.count = 0
        self.mean = None
        self.m2 = None

    def add(self, observation):
        value = wrist(observation)[0].float()
        assert observation.shape[0] == 1
        self.count += 1
        if self.mean is None:
            self.mean, self.m2 = value.clone(), torch.zeros_like(value)
        else:
            delta = value - self.mean
            self.mean.add_(delta / self.count)
            self.m2.add_(delta * (value - self.mean))

    def ready(self):
        assert self.count > 1
        std = (self.m2 / (self.count - 1)).clamp_min(0).sqrt()
        floor = (lower_median(std) * .05).clamp_min(1e-3)
        return self.mean, torch.maximum(std, floor)


def distance(memory, mean, scale):
    residual = wrist(memory).float() - mean
    return (residual / scale).square().mean(dim=-1).sqrt()


@dataclass
class Guard:
    mean: torch.Tensor
    scale: torch.Tensor
    radius: torch.Tensor

    def correction(self, memory):
        value = wrist(memory)
        observed = distance(memory, self.mean, self.scale)
        shrink = (1 - self.radius / observed.clamp_min(1e-6)).clamp(0., MAX_SHRINK)
        change = (self.mean - value.float()) * shrink[..., None]
        return change, shrink, observed

    def modify(self, source, memories):
        change, shrink, observed = self.correction(source)
        modified = []
        represented = torch.zeros_like(shrink, dtype=torch.bool)
        for original in memories:
            result = original.clone()
            old = wrist(original)
            after = (old.float() + change).to(old.dtype)
            wrist(result).copy_(torch.where(shrink[..., None] > 0, after, old))
            represented |= (wrist(result) != old).any(dim=-1)
            modified.append(result)
        return modified, shrink, observed, represented


def self_test():
    features = torch.zeros(1, 784, 8, dtype=torch.bfloat16)
    baseline = features.clone()
    wrist(features)[0, 1, 0, 0] = 8
    mean = torch.zeros(2, 14, 14, 8)
    guard = Guard(mean, torch.ones_like(mean), torch.ones(2, 14, 14)*1.8)
    result, active, _, represented = guard.modify(features, [features, features+1])
    assert int((active>0).sum()) == int(represented.sum()) == 1
    assert torch.equal(result[0][0, :392], baseline[0, :392])
    x = result[0].reshape(1, 2, 14, 28, 8)
    assert not torch.any(x[:, :, :, :14]) and float(wrist(result[0])[0, 1, 0, 0, 0]) == 5.59375
    assert torch.equal(guard.modify(baseline, [baseline])[0][0], baseline)
    assert float(wrist(features)[0, 1, 0, 0, 0]) == 8
    moments = Moments()
    for k in (1, 2, 3):
        moments.add(torch.ones_like(features)*k)
    center, scale = moments.ready()
    assert torch.equal(center, torch.ones_like(mean)*2) and torch.equal(scale, torch.ones_like(mean))
    even = torch.tensor([[3., 1., 4., 2.], [8., 8., 8., 7.]])
    assert torch.equal(lower_median(even), even.median(dim=-1, keepdim=True).values)
    return {'location_and_time_preserved': True, 'inactive_bitwise_identity': True,
            'advertised_clip_and_canonical_input_immutable': True, 'sample_variance_exact': True,
            'deterministic_sort_matches_old_lower_median': True}


def gpu_self_test():
    torch.use_deterministic_algorithms(True)
    values = torch.arange(16, dtype=torch.float32, device='cuda').reshape(2, 8)
    assert torch.equal(lower_median(values).cpu(), values.cpu().median(dim=-1, keepdim=True).values)
    expected = torch.quantile(values.cpu(), QUANTILE, dim=0)
    torch.testing.assert_close(torch.quantile(values, QUANTILE, dim=0).cpu(), expected)
    print('CUDA deterministic lower median and radius quantile verified', flush=True)
