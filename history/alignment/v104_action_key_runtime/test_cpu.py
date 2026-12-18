"""CPU contracts, not a full-C0 GPU/teacher/training/control qualification."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
import torch

from .capture import actual_keys, first_repeat
from .objective import key_relation_loss, key_metrics
from v97_temporal_correspondence.objective import native_fields, relations, bidirectional_KL

ROOT = Path(__file__).resolve().parents[2]


def tiny_native():
    """Real vendored actor class; original16 blocks/784 memory, reduced width."""
    sys.path.insert(0, str(ROOT / 'phase1/vendor/DiT4DiT'))
    from DiT4DiT.model.modules.action_model.ActionDiT import FlowmatchingActionHead, DiTConfig
    DiTConfig['v104_CPU'] = dict(input_embedding_dim=32, num_attention_heads=4, attention_head_dim=8)
    cfg = NS(hidden_size=32, action_model_type='v104_CPU',
             diffusion_model_cfg=dict(num_layers=16, output_dim=32, interleave_self_attention=True,
                                      cross_attention_dim=32, positional_embeddings='sinusoidal'),
             action_dim=8, action_horizon=8, future_action_window_size=7, num_inference_timesteps=4,
             state_dim=16, add_pos_embed=True, max_seq_len=32, noise_beta_alpha=1.5,
             noise_beta_beta=1., noise_s=.999, num_timestep_buckets=1000)
    return FlowmatchingActionHead(NS(framework=NS(action_model=cfg))).eval().requires_grad_(False)


def fields(batch=2):
    return {i: torch.randn(batch, 784, 12, requires_grad=True) for i in range(8)}


class Contracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(104)

    def test_real_native_forward_capture_and_replay_gradients(self):
        native = tiny_native()
        head = NS(native=native)
        memory = torch.randn(1, 784, 32, requires_grad=True)
        context = memory.repeat_interleave(4, 0)
        actions, mask, state = torch.randn(4, 8, 8), torch.ones(4, 8, 8), torch.randn(4, 1, 16)
        before_state = copy.deepcopy(native.state_dict())
        before_rng = torch.get_rng_state().clone()
        reference = native(context, actions, mask, state)
        after_rng = torch.get_rng_state().clone()
        torch.set_rng_state(before_rng)
        with actual_keys(head) as records:
            actual = native(context, actions, mask, state)
        self.assertTrue(torch.equal(reference, actual))
        self.assertTrue(torch.equal(after_rng, torch.get_rng_state()))
        keys = first_repeat(records)
        current, future = torch.randn(1, 2, 64, 24, requires_grad=True), torch.randn(1, 2, 64, 24, requires_grad=True)
        captured_loss = key_relation_loss(keys, current, future, torch.tensor([True]), 'future')
        before_loss_rng = torch.get_rng_state().clone()
        replayed = {}
        for index, row in records.items():
            module = native.model.transformer_blocks[2 * index].attn1.to_k
            result = module(row['memory'])
            self.assertTrue(torch.equal(result, row['output']))
            replayed[index] = result[:1]
            self.assertFalse(module._forward_hooks)
        replay_loss = key_relation_loss(replayed, current, future, torch.tensor([True]), 'future')
        self.assertTrue(torch.equal(captured_loss, replay_loss))
        self.assertTrue(torch.equal(before_loss_rng, torch.get_rng_state()))
        ga = torch.autograd.grad(captured_loss, memory, retain_graph=True)[0]
        gb = torch.autograd.grad(replay_loss, memory, retain_graph=True)[0]
        self.assertTrue(torch.equal(ga, gb))
        self.assertGreater(float(ga.norm()), 0.)
        teacher_grads = torch.autograd.grad(captured_loss, [current, future], allow_unused=True)
        self.assertEqual(teacher_grads, (None, None))
        self.assertTrue(all(torch.equal(value, native.state_dict()[name]) for name, value in before_state.items()))

    def test_native_sampler_unchanged_after_capture_loss(self):
        native = tiny_native()
        head = NS(native=native)
        memory, state = torch.randn(1, 784, 32), torch.randn(1, 1, 16)
        torch.manual_seed(81)
        before = native.predict_action(memory, state)
        with actual_keys(head) as observed:
            native(memory.repeat(4, 1, 1), torch.randn(4, 8, 8), torch.ones(4, 8, 8), state.repeat(4, 1, 1))
        key_relation_loss(first_repeat(observed), torch.randn(1, 2, 64, 20),
                          torch.randn(1, 2, 64, 20), torch.tensor([True]), 'future')
        torch.manual_seed(81)
        after = native.predict_action(memory, state)
        self.assertEqual(tuple(after.shape), (1, 8, 8))
        self.assertTrue(torch.equal(before, after))

    def test_hook_cleanup_on_exception_and_missing_reader(self):
        native = tiny_native()
        head = NS(native=native)
        with self.assertRaisesRegex(RuntimeError, 'test exception'):
            with actual_keys(head):
                raise RuntimeError('test exception')
        for index in range(8):
            self.assertFalse(native.model.transformer_blocks[2 * index].attn1.to_k._forward_hooks)
        with self.assertRaisesRegex(AssertionError, 'Missing'):
            with actual_keys(head):
                pass
        for index in range(8):
            self.assertFalse(native.model.transformer_blocks[2 * index].attn1.to_k._forward_hooks)

    def test_invalid_nan_teacher_mask_and_current_control(self):
        keys = fields()
        current = torch.randn(2, 2, 64, 16, requires_grad=True)
        future = torch.randn(2, 2, 64, 16, requires_grad=True)
        with torch.no_grad():
            current[1] = float('nan'); future[1] = float('nan')
        loss = key_relation_loss(keys, current, future, torch.tensor([True, False]), 'future')
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        self.assertTrue(all(float(k.grad[0].norm()) > 0 and float(k.grad[1].abs().sum()) == 0 for k in keys.values()))
        self.assertIsNone(current.grad); self.assertIsNone(future.grad)
        empty = key_relation_loss(keys, torch.full_like(current, float('nan')),
                                  torch.full_like(future, float('nan')), torch.tensor([False, False]), 'future')
        self.assertEqual(float(empty), 0.)
        first = key_relation_loss(keys, current, future, torch.tensor([True, False]), 'current')
        changed = key_relation_loss(keys, current, torch.full_like(future, float('nan')),
                                    torch.tensor([True, False]), 'current')
        self.assertTrue(torch.equal(first, changed))

    def test_both_time_groups_and_all_readers_receive_gradient(self):
        keys = fields(batch=1)
        loss = key_relation_loss(keys, torch.randn(1, 2, 64, 20),
                                 torch.randn(1, 2, 64, 20), torch.tensor([True]), 'future')
        loss.backward()
        for key in keys.values():
            grad = key.grad.reshape(1, 2, 14, 2, 14, 12)
            for time in range(2):
                for camera in range(2):
                    self.assertGreater(float(grad[:, time, :, camera].norm()), 0.)

    def test_layout_metrics_and_no_reader_selection(self):
        # Native flattening is time,row,camera,column, not camera-major blocks.
        tagged = torch.zeros(1, 2, 14, 2, 14, 3)
        for time in range(2):
            for camera in range(2):
                tagged[:, time, :, camera] = 10 * time + camera
        mapped = native_fields(tagged.reshape(1, 784, 3))
        for time in range(2):
            for camera in range(2):
                self.assertTrue(torch.allclose(mapped[:, time, camera], torch.full_like(mapped[:, time, camera], 10 * time + camera)))
        keys = fields(batch=1)
        current, future = torch.randn(1, 2, 64, 20), torch.randn(1, 2, 64, 20)
        rows = key_metrics(keys, current, future, torch.tensor([True]))
        self.assertEqual(len(rows), 16)
        self.assertEqual({(r['reader'], r['view']) for r in rows}, {(i, v) for i in range(8) for v in ['external', 'wrist']})
        field = native_fields(keys[3]);student = relations(field[:, 0], field[:, 1]);truth = relations(current, future)
        expected = float(bidirectional_KL(student[:, 1], truth[:, 1]))
        self.assertEqual(next(r['future_KL'] for r in rows if r['reader'] == 3 and r['view'] == 'wrist'), expected)

    def test_runtime_cache_consumed_and_cleared_on_failure(self):
        from .runtime import Runtime
        rt = Runtime.__new__(Runtime)  # No C0/model/teacher is loaded by this cache fixture.
        features = {17: torch.randn(1, 784, 12, requires_grad=True)}
        rt.arm = 'none';rt._action_key_outputs = fields(batch=1)
        self.assertEqual(float(rt.auxiliary(features, None)), 0.)
        self.assertIsNone(rt._action_key_outputs)
        with self.assertRaises(AssertionError):
            rt.auxiliary(features, None)
        rt.arm = 'future';rt._action_key_outputs = fields(batch=1)
        with self.assertRaises((TypeError, ValueError)):
            rt.auxiliary(features, None)
        self.assertIsNone(rt._action_key_outputs)


if __name__ == '__main__':
    unittest.main()
