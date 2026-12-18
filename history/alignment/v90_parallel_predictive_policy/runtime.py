"""Original warm policy/sampler with separately supervised predictive states.

No teacher or future item is accepted by the action-facing memory interface.
This implementation has not yet undergone nonzero full-policy restore testing.
"""
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn

from v7.runtime import WarmRuntime
from v6.readout import tensor_digest
from v6.checkpoint import rng
from v34.verify_training import same_values
from v33.common import write, sha
from v66_arps.state import PredictiveState, SupervisionHeads
from v66_arps.losses import state_loss
from v66_arps.controls import present_state_loss
from v67_arps.teacher import Teacher
from v89_parallel_predictive_reader.reader import ParallelPredictiveReader


class NativeStateMemory(NamedTuple):
    native: list
    states: torch.Tensor


class PredictiveActionExpert(nn.Module):
    def __init__(self, original_warm_head, predictor, reader):
        super().__init__()
        self.base = original_warm_head
        self.predictor = predictor
        self.reader = reader
        self.reader.install(self.native)

    @property
    def native(self):
        return self.base.native

    @property
    def bridge(self):
        return self.base.bridge

    @property
    def dtype(self):
        return self.native.dtype

    @property
    def routing_trace(self):
        return [row['reader'] for row in self.reader.trace]

    def memory(self, features):
        assert all(isinstance(k, int) for k in features)
        return NativeStateMemory(self.bridge(features), self.predictor(features))

    def forward(self, memory, actions, mask, state, repeats=4):
        assert isinstance(memory, NativeStateMemory)
        with self.reader.routed(memory.states):
            return self.base(memory.native, actions, mask, state, repeats=repeats)

    @torch.no_grad()
    def predict_action(self, memory, state):
        assert isinstance(memory, NativeStateMemory)
        with self.reader.routed(memory.states):
            return self.base.predict_action(memory.native, state)


class Runtime(WarmRuntime):
    def __init__(self, out, arm, seed=0, inference=False):
        assert arm in ('none', 'current', 'future')
        super().__init__(out, 'warm_baseline', seed, inference=True)
        self.arm = arm
        self.mode = 'parallel_predictive_' + arm
        original = self.model.action_model
        native_before = tensor_digest(original)
        # Same order/seed as the full-C0 v89 probe; shared across all three arms.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(89000 + seed);torch.cuda.manual_seed_all(89000 + seed)
            predictor = PredictiveState().cuda()
            heads = SupervisionHeads().cuda()
            dims = [original.native.model.transformer_blocks[2*i].dim for i in range(8)]
            reader = ParallelPredictiveReader(dims).cuda()
        self.model.action_model = PredictiveActionExpert(original, predictor, reader)
        self.model.state_heads = heads
        assert tensor_digest(original) == native_before
        self.teacher = None
        if arm != 'none' and not inference:
            before = rng();self.teacher = Teacher();assert same_values(before, rng())
        self.initialization.update(mode=self.mode, arm=arm,
            common_action_predictor_reader_sha256=tensor_digest(self.model.action_model),
            common_loss_heads_sha256=tensor_digest(heads),
            integration_source_sha256=sha(__file__),reader_source_sha256=sha(Path(__file__).resolve().parents[1]/'v89_parallel_predictive_reader/reader.py'),
            native_policy='Original BF16 action DiT; base frozen, existing Q/V LoRA trainable; original8 residual readers',
            input='Original784memory retained; separate32predicted states only from current observation video pass H8/H17/H27',
            predicted_horizons=[[2,4,6,8],[10,12,14,16]],cameras=['external','wrist'],queries_per_horizon_camera=8,
            state_source='Predicted, never true future input',teacher_loss_only=True,online_teacher=False,
            original_action_sampler_positions_normalization=True,innovation_weight=0,
            training_or_control_gain_not_yet_established=True)
        self.model.eval()
        write(Path(out)/'initialization.json',self.initialization)

    def memories(self, features, current):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return self.model.action_model.memory(features)

    def action_loss(self, features, item):
        memory = self.memories(features, item['current'])
        # Reuse the original casting, repeats, masking and FM implementation.
        loss = super().action_loss(memory, item)
        return loss, memory.states

    def representation_loss(self, states, targets):
        if self.arm == 'none':
            return states.float().sum()*0, {}
        current, future, valid, metadata = targets
        with torch.autocast('cuda', dtype=torch.bfloat16):
            prediction = self.model.state_heads(states)
            values = present_state_loss(prediction,current,valid) if self.arm=='current' else state_loss(prediction,current,future,valid)
        second = values['second_current'] if self.arm=='current' else values['delta']
        return values['total'],dict(absolute=float(values['absolute'].detach()),second=float(second.detach()),
            valid=valid[0].tolist(),target_metadata=metadata)

    def train_mode(self):
        self.model.eval();self.e.transformer.train()
        self.model.action_model.train();self.model.state_heads.train()


def optimizer(runtime):
    original, fresh = [], []
    for name, value in runtime.model.named_parameters():
        if not value.requires_grad:
            continue
        assert value.dtype == torch.float32, name
        added = name.startswith(('action_model.predictor.', 'action_model.reader.', 'state_heads.'))
        (fresh if added else original).append(value)
    assert original and fresh
    return torch.optim.AdamW([dict(params=original,lr=1e-5,name='original_video_action_LoRA_and_bridge'),
        dict(params=fresh,lr=1e-4,name='new_predictor_reader_loss_heads')],betas=(.9,.95),weight_decay=1e-8)
