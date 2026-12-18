"""CPU regression checks for the projection's geometry and missing gradients."""
import json
import torch
from .projection import inner, project_auxiliary


def main():
    cases = [([1., 0.], [-1., 2.]), ([1., 0.], [1., 2.]),
             ([0., 0.], [1., 2.]), ([1., 0.], [-1., 0.])]
    for first, second in cases:
        action, auxiliary = [torch.tensor(first)], [torch.tensor(second)]
        saved = auxiliary[0].clone()
        rng = torch.get_rng_state()
        projected, coefficient = project_auxiliary(action, auxiliary)
        assert float(inner(action, projected)) >= -1e-6
        assert torch.equal(saved, auxiliary[0]) and torch.equal(rng, torch.get_rng_state())
        if coefficient >= 0:
            assert torch.equal(projected[0], saved)
    action = [torch.tensor([1.]), torch.tensor([2.]), None]
    auxiliary = [torch.tensor([-1.]), None, torch.tensor([3.])]
    projected, coefficient = project_auxiliary(action, auxiliary)
    assert coefficient == -0.2
    assert abs(float(inner(action, projected))) < 1e-6
    assert torch.equal(projected[2], auxiliary[2])
    assert project_auxiliary([None], [None]) == ([None], 0.0)
    print(json.dumps(dict(status='completed', cases=6, device='cpu',
                         geometry=True, missing_gradients=True, inputs_unchanged=True, rng_unchanged=True)))


if __name__ == '__main__':
    main()
