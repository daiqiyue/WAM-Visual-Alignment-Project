"""CPU structural tests; reduced random native head is not a trained policy evaluation."""
import copy
import json
import os
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace as NS
import torch
from torch import nn
from ..temporal import TargetTimeline
from ..state import PredictiveState, StateActionExpert, SupervisionHeads, current_camera_tokens
from ..losses import state_loss, representation_loss, FrozenInnovationMetric
from ..probe import fit_innovation_probe

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'phase1/vendor/DiT4DiT'))


def inputs():
    return {k: torch.randn(2, 16, 16, requires_grad=True) for k in (8, 17, 27)}


def predictor():
    return PredictiveState(video_dim=16, width=32, layers=(8, 17, 27), grid=2,
        queries_per_camera=2, depth=2, heads=4)


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(66)

    def test_time_and_episode_end_masks(self):
        timeline = TargetTimeline()
        row = timeline.targets(3, 20)
        self.assertEqual(row['current_clip'], (0, 0, 0, 3))
        self.assertEqual(row['horizons'][0]['endpoints'], (5, 7, 9, 11))
        self.assertEqual(row['horizons'][1]['endpoints'], (13, 15, 17, 19))
        for group in row['horizons']:
            for endpoint, clip in zip(group['endpoints'], group['clips']):
                self.assertLessEqual(max(clip), endpoint)
        self.assertFalse(timeline.targets(4, 20)['horizons'][1]['valid'])
        self.assertEqual(timeline.targets(4, 20)['horizons'][1]['endpoints'], ())

    def test_camera_layout_and_no_direct_future_slots(self):
        tensor = torch.arange(16.).reshape(1, 16, 1).requires_grad_()
        field = current_camera_tokens(tensor, grid=2)
        self.assertEqual(field[0, 0, :, 0].tolist(), [0., 1., 4., 5.])
        self.assertEqual(field[0, 1, :, 0].tolist(), [2., 3., 6., 7.])
        field.sum().backward()
        self.assertEqual(float(tensor.grad[:, 8:].abs().sum()), 0.)

    def test_both_losses_reach_all_action_input_layers(self):
        feature = inputs()
        encoder = predictor()
        decoder = SupervisionHeads(width=32, teacher_dim=12, queries_per_camera=2, teacher_grid=2, heads=4)
        states = encoder(feature)
        self.assertEqual(states.shape, (2, 8, 32))
        predictions = decoder(states)
        teacher = torch.randn(2, 2, 4, 12, requires_grad=True)
        future = torch.randn(2, 2, 2, 4, 12, requires_grad=True)
        losses = state_loss(predictions, teacher, future, torch.ones(2, 2, dtype=torch.bool))
        action_surrogate = nn.Linear(32, 7)(states).square().mean()
        for objective in [losses['total'], action_surrogate]:
            gradients = torch.autograd.grad(objective, list(feature.values()), retain_graph=True)
            self.assertTrue(all(float(g[:, :8].norm()) > 0 for g in gradients))
            self.assertTrue(all(float(g[:, 8:].abs().sum()) == 0 for g in gradients))
        losses['total'].backward()
        self.assertIsNone(teacher.grad)
        self.assertIsNone(future.grad)

    def test_invalid_and_zero_change_targets(self):
        pred = torch.randn(2, 2, 2, 4, 12, requires_grad=True)
        target = torch.zeros_like(pred)
        target[:, 1] = float('nan')
        loss = representation_loss(pred, target, torch.tensor([[1, 0], [1, 0]], dtype=torch.bool))
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        self.assertEqual(float(pred.grad[:, 1].abs().sum()), 0.)
        empty = representation_loss(pred, torch.full_like(pred, float('nan')), torch.zeros(2, 2, dtype=torch.bool))
        self.assertEqual(float(empty), 0.)

    def test_state_is_needed_and_teacher_heads_are_removable(self):
        encoder = predictor().eval()
        feature = inputs()
        before = encoder(feature)
        altered = {k: v.detach().clone() for k, v in feature.items()}
        for v in altered.values():
            v[:, 8:] = torch.randn_like(v[:, 8:]) * 1e4
        self.assertTrue(torch.equal(before, encoder(altered)))
        changed = {k: v.detach().clone() for k, v in feature.items()}
        changed[17][:, :8] += torch.linspace(-1., 1., 16)
        self.assertFalse(torch.equal(before, encoder(changed)))

    def test_innovation_fit_is_train_only_episode_disjoint(self):
        context, delta = torch.randn(32, 5), torch.randn(32, 2, 2, 4)
        actions = torch.randn(32, 7)
        episodes = [i // 4 for i in range(32)]
        probe = fit_innovation_probe(context, delta, actions, episodes)
        self.assertEqual(probe['weights'].shape, (16, 7))
        for fold in probe['episode_folds']:
            self.assertFalse(set(fold['train_episodes']) & set(fold['heldout_episodes']))
        with self.assertRaises(AssertionError):
            fit_innovation_probe(context, delta, actions, episodes, split='validation')
        metric = FrozenInnovationMetric(probe['weights'])
        pred = torch.randn(2, 2, 2, 3, 4, requires_grad=True)
        target = torch.randn_like(pred, requires_grad=True)
        metric(pred, target, torch.ones(2, 2, dtype=torch.bool)).backward()
        self.assertGreater(float(pred.grad.norm()), 0.)
        self.assertIsNone(target.grad)
        self.assertFalse(list(metric.parameters()))

    def test_real_native_head_positions_forward_sampler_restore(self):
        # Real vendored implementation, small random dimensions for CPU only.
        from DiT4DiT.model.modules.action_model.ActionDiT import FlowmatchingActionHead, DiTConfig
        DiTConfig['v66_CPU'] = dict(input_embedding_dim=32, num_attention_heads=4, attention_head_dim=8)
        config = NS(hidden_size=32, action_model_type='v66_CPU',
            diffusion_model_cfg=dict(num_layers=4, output_dim=32, interleave_self_attention=True,
                cross_attention_dim=32, positional_embeddings='sinusoidal'),
            action_dim=8, action_horizon=8, future_action_window_size=7, num_inference_timesteps=4, state_dim=16,
            add_pos_embed=True, max_seq_len=32, noise_beta_alpha=1.5, noise_beta_beta=1.,
            noise_s=.999, num_timestep_buckets=1000)
        native = FlowmatchingActionHead(NS(framework=NS(action_model=config)))
        actor = StateActionExpert(native, predictor(), video_dim=32)
        features = inputs()
        actions, mask, proprio = torch.randn(2, 8, 8), torch.ones(2, 8, 8), torch.randn(2, 1, 16)
        positions, contexts = [], []
        handle = native.position_embedding.register_forward_pre_hook(lambda m, args: positions.append(args[0].clone()))
        handles = []
        for index, block in enumerate(native.model.transformer_blocks):
            if index % 2 == 0:
                def observe(module, args, kwargs):
                    contexts.append(tuple(kwargs['encoder_hidden_states'].shape))
                handles.append(block.register_forward_pre_hook(observe, with_kwargs=True))
        opt = torch.optim.AdamW(actor.parameters(), lr=1e-4)
        def update():
            opt.zero_grad(set_to_none=True)
            loss, _ = actor(features, actions, mask, proprio, repeats=2)
            loss.backward()
            self.assertGreater(float(actor.predictor.input[1].weight.grad.norm()), 0.)
            opt.step()
            return loss.detach().clone()
        update()
        saved = copy.deepcopy(dict(model=actor.state_dict(), optimizer=opt.state_dict(), rng=torch.get_rng_state()))
        first = update()
        expected = copy.deepcopy(actor.state_dict())
        actor.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer']); torch.set_rng_state(saved['rng'])
        self.assertTrue(torch.equal(first, update()))
        self.assertTrue(all(torch.equal(v, actor.state_dict()[k]) for k, v in expected.items()))
        # The deployed actor contains neither teacher nor supervision decoders.
        self.assertFalse(any('teacher' in name or 'absolute' in name or 'delta' in name for name in actor.state_dict()))
        actor.eval()
        torch.manual_seed(81); a = actor.predict_action(features, proprio)
        torch.manual_seed(81); b = actor.predict_action(features, proprio)
        self.assertTrue(torch.equal(a, b)); self.assertEqual(a.shape, (2, 8, 8))
        self.assertTrue(all(torch.equal(p, torch.arange(8)) for p in positions))
        self.assertTrue(all(shape[1] == 8 for shape in contexts))  # reduced query count: 2h*2v*2q
        handle.remove()
        for h in handles: h.remove()


if __name__ == '__main__':
    torch.set_num_threads(2)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CoreTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    receipt = dict(status='completed' if result.wasSuccessful() else 'failed',
        tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
        CPU_job=os.environ.get('SLURM_JOB_ID'), CUDA_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
        scope='CPU structural checks; reduced random native class, not fullC0/GPU/pretrainedteacher/training/rollout',
        full_policy_GPU_test='not run', pretrained_VJEPA_teacher_test='not run', new_rollouts=0)
    (Path(__file__).parent / 'CPU_tests_completed.json').write_text(json.dumps(receipt, indent=2) + '\n')
    sys.exit(not result.wasSuccessful())
