"""CPU regression checks for camera/time layout and detached weights."""
import unittest
import torch
from .losses import flatten_groups, sensitivity_weights, view_groups


class WeightTests(unittest.TestCase):
    def test_layout(self):
        values = torch.arange(784).reshape(1, 784)
        groups = view_groups(values)
        self.assertTrue(torch.equal(flatten_groups(groups), values))
        self.assertEqual(groups[0, 0, 0, 14].item(), 28)
        self.assertEqual(groups[0, 0, 1, 0].item(), 14)
        self.assertEqual(groups[0, 1, 0, 0].item(), 392)

    def test_detached_and_group_normalized(self):
        memories = [torch.randn(1, 784, 4, requires_grad=True) for _ in range(8)]
        action = sum(value.square().mean() for value in memories)
        weights, scores = sensitivity_weights(action, memories)
        self.assertFalse(weights.requires_grad)
        self.assertFalse(scores.requires_grad)
        self.assertTrue(torch.allclose(view_groups(weights).mean(-1), torch.ones(1, 2, 2)))
        self.assertGreaterEqual(weights.min().item(), .5)
        action.backward()
        self.assertTrue(all(value.grad is not None for value in memories))

    def test_zero_sensitivity_preserves_uniform(self):
        memories = [torch.randn(1, 784, 3, requires_grad=True) for _ in range(8)]
        weights, _ = sensitivity_weights(sum(value.sum() * 0 for value in memories), memories)
        self.assertTrue(torch.equal(weights, torch.ones_like(weights)))


if __name__ == '__main__':
    unittest.main()
