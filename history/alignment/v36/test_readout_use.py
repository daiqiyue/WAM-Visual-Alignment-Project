"""Numerical references independent of the experiment's learned residuals."""
import unittest
import torch
from .probe_readout_use import memory_metrics


class AdditionMetricsTests(unittest.TestCase):
    def operands(self, increment):
        raw = torch.ones(1, 784, 2048, dtype=torch.bfloat16)
        delta = torch.full((1, 392, 2048), increment, dtype=torch.bfloat16)
        fused = torch.cat([raw[:, :392] + delta, raw[:, 392:]], 1)
        return raw, fused, delta

    def test_sub_half_ULP_increment_is_hidden_only_by_BF16(self):
        value = memory_metrics(*self.operands(2 ** -10))
        self.assertEqual(value['FP32_changed_elements'], 392 * 2048)
        self.assertEqual(value['BF16_changed_elements'], 0)
        self.assertEqual(value['addition_hidden_fraction_of_FP32_changes'], 1)

    def test_exactly_representable_increment_survives(self):
        value = memory_metrics(*self.operands(2 ** -4))
        self.assertEqual(value['BF16_changed_elements'], 392 * 2048)
        self.assertEqual(value['addition_hidden_elements'], 0)
        self.assertEqual(value['BF16_vs_FP32_addition_error_RMS'], 0)

    def test_zero_residual_is_not_quantization_failure(self):
        value = memory_metrics(*self.operands(0))
        self.assertEqual(value['nonzero_delta_elements'], 0)
        self.assertIsNone(value['addition_hidden_fraction_of_FP32_changes'])

    def test_future_modification_is_rejected(self):
        raw, fused, delta = self.operands(2 ** -4)
        fused[:, 392:] += 1
        with self.assertRaises(AssertionError):
            memory_metrics(raw, fused, delta)


if __name__ == '__main__':
    unittest.main()
