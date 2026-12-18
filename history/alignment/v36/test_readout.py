import unittest
import torch

from .readout import CurrentSemanticReadout, arrange_current


class CurrentReadoutTests(unittest.TestCase):
    def setUp(self):
        self.readout = CurrentSemanticReadout(teacher_dim=8, video_dim=32, width=4)
        self.memories = [torch.randn(1, 784, 32).to(torch.bfloat16) for _ in range(8)]
        self.current = torch.randn(1, 392, 8)

    def test_camera_columns(self):
        values = torch.stack([torch.ones(14, 14, 8), 2 * torch.ones(14, 14, 8)])
        grid = arrange_current(values).reshape(1, 14, 28, 8)
        self.assertTrue(torch.equal(grid[:, :, :14], torch.ones(1, 14, 14, 8)))
        self.assertTrue(torch.equal(grid[:, :, 14:], 2 * torch.ones(1, 14, 14, 8)))

    def test_zero_path_exact(self):
        out = self.readout(self.memories, self.current)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(out, self.memories)))

    def test_nonzero_path_only_changes_current(self):
        torch.nn.init.normal_(self.readout.layers[-1].weight, std=.2)
        out = self.readout(self.memories, self.current)
        self.assertTrue(any(not torch.equal(a[:, :392], b[:, :392]) for a, b in zip(out, self.memories)))
        self.assertTrue(all(torch.equal(a[:, 392:], b[:, 392:]) for a, b in zip(out, self.memories)))

    def test_source_gradient_rejected(self):
        with self.assertRaises(AssertionError):
            self.readout(self.memories, self.current.requires_grad_())

    def test_forward_does_not_draw_random_numbers(self):
        before = torch.get_rng_state()
        self.readout(self.memories, self.current)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_readout_output_receives_gradient_at_zero_init(self):
        out = self.readout(self.memories, self.current)
        loss = sum(v[:, :392].float().square().mean() for v in out)
        gradient, = torch.autograd.grad(loss, [self.readout.layers[-1].weight])
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.norm()), 0)


if __name__ == '__main__':
    unittest.main()
