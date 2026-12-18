"""CPU contracts: mixed precision, gradients, RNG, routing, initialization, restore.

Small deterministic fixtures test the adapter; a separate real native-head
construction checks the released architecture. No GPU or policy training.
"""
import ast
import copy
import gc
import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .head import (FP32MasterNative, ProtocolMultiLayerHead, ProtocolStateActionExpert,
                   build_native_head)
from v66_arps.state import PredictiveState, StateActionExpert

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parent


def fingerprint(module):
    h = hashlib.sha256()
    for n,p in module.state_dict().items():
        h.update(n.encode())
        h.update(p.detach().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def lora_class():
    source = ROOT / 'alignment/src/runtime.py'
    parsed = ast.parse(source.read_text())
    node = next(n for n in parsed.body if isinstance(n, ast.ClassDef) and n.name == 'LoRALinear')
    namespace = dict(torch=torch, nn=nn, F=F, np=np)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['LoRALinear']


def native_architecture():
    """Construct the real head only, without loading Cosmos/C0 weights."""
    from omegaconf import OmegaConf
    sys.path.insert(0, str(ROOT/'phase1/vendor/DiT4DiT'))
    from DiT4DiT.model.modules.action_model.ActionDiT import FlowmatchingActionHead
    config_path = ROOT/'phase1/assets/mondo-robotics/dit4dit-model/dit4dit_libero/config.yaml'
    config = OmegaConf.load(config_path)
    assert config.framework.action_model.diffusion_model_cfg.cross_attention_dim == 2048
    torch.manual_seed(82001)
    native = FlowmatchingActionHead(config).bfloat16().eval().requires_grad_(False)
    original_parameters = sum(p.numel() for p in native.parameters())
    assert original_parameters == 163073544
    LoRA = lora_class()
    matched = []
    for name, child in list(native.named_modules()):
        if isinstance(child, nn.Linear) and name.rsplit('.',1)[-1] in ['to_q','to_v']:
            parent, leaf = name.rsplit('.',1)
            setattr(native.get_submodule(parent), leaf, LoRA(child,rank=8))
            matched.append(name)
    lora_parameters = sum(p.numel() for p in native.parameters() if p.requires_grad)
    assert lora_parameters == 475136
    before = fingerprint(native)
    full, contract = build_native_head(native,initialization='reference',scope='full')
    assert fingerprint(native) == before
    assert contract['trainable_parameters'] == original_parameters+lora_parameters
    assert len(full.model.transformer_blocks) == 16 and full.model.config.interleave_self_attention
    assert full.dtype == torch.bfloat16 and full.action_horizon == 8 and full.num_inference_timesteps == 4
    original_state, master_state = native.state_dict(), full.dispatch.native.state_dict()
    assert set(original_state) == set(master_state)
    for name, value in original_state.items():
        assert torch.equal(value,master_state[name].to(value.dtype)),name
    del original_state,master_state
    rng = torch.get_rng_state().clone()
    fresh, fresh_contract = build_native_head(native,initialization='random',scope='full',seed=82200)
    assert torch.equal(rng,torch.get_rng_state())
    assert fresh_contract['trainable_parameters'] == contract['trainable_parameters']
    assert set(fresh.state_dict()) == set(full.state_dict())
    assert fingerprint(fresh) != fingerprint(full)
    result = dict(status='completed_CPU_native_architecture_construction',
                  config_source=str(config_path),config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                  pretrained_C0_weights_loaded=False,real_policy_forward_run=False,GPU_used=False,
                  original_native_parameters=original_parameters,LoRA_parameters=lora_parameters,
                  full_trainable_parameters=contract['trainable_parameters'],native_LoRA_modules=len(matched),
                  original16block_architecture_preserved=True,original8action_4step_sampler_preserved=True,
                  cross_attention_dim=2048,full_reference_contract=contract,fresh_contract=fresh_contract,
                  all_original_parameter_values_roundtrip_exact=True,reference_values_unchanged=True,
                  fresh_full_construction_RNG_preserved=True,GPU_zero_update_parity='not_run',
                  optimizer_updates=0,new_rollouts=0)
    (BASE/'CPU_architecture_completed.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


class TinyBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.to_q = nn.Linear(width, width)
        self.to_v = nn.Linear(width, width)

    def forward(self, hidden_states, encoder_hidden_states=None):
        memory = hidden_states if encoder_hidden_states is None else encoder_hidden_states.mean(1, keepdim=True)
        return hidden_states * .8 + self.to_q(hidden_states) * .05 + self.to_v(memory) * .05


class TinyCore(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.time = nn.Linear(width, width)
        self.transformer_blocks = nn.ModuleList([TinyBlock(width) for _ in range(16)])
        self.config = SimpleNamespace(interleave_self_attention=True)

    def forward(self, hidden_states, encoder_hidden_states):
        x = hidden_states + self.time(hidden_states) * .05
        for i, block in enumerate(self.transformer_blocks):
            x = block(hidden_states=x, encoder_hidden_states=encoder_hidden_states if i % 2 == 0 else None)
        return x


class TinyHead(nn.Module):
    def __init__(self, full_config=None):
        super().__init__()
        self.full_config = full_config or SimpleNamespace(width=8)
        width = self.full_config.width
        self.model = TinyCore(width)
        self.action_encoder = nn.Linear(width, width)
        self.state_encoder = nn.Linear(width, width)
        self.position_embedding = nn.Embedding(16, width)
        self.action_decoder = nn.Linear(width, width)
        self.config = SimpleNamespace(action_horizon=8, action_dim=width)
        self.action_dim, self.action_horizon, self.num_inference_timesteps = width, 8, 4

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def velocity(self, context, actions, state):
        x = self.action_encoder(actions) + self.position_embedding(torch.arange(8))[None]
        x = torch.cat([self.state_encoder(state), x], 1)
        return self.action_decoder(self.model(hidden_states=x, encoder_hidden_states=context))[:, -8:]

    def forward(self, vl_embs, actions, action_mask, state=None, encoder_attention_mask=None):
        noise = torch.randn_like(actions)
        t = torch.rand(actions.shape[0], 1, 1, dtype=actions.dtype)
        velocity = self.velocity(vl_embs, (1-t)*actions+t*noise, state)
        return (((velocity - (noise-actions))**2)*action_mask).sum()/action_mask.sum()

    @torch.no_grad()
    def predict_action(self, vl_embs, state=None):
        actions = torch.randn(vl_embs.shape[0], 8, self.action_dim, dtype=vl_embs.dtype)
        for _ in range(4):
            actions = actions - self.velocity(vl_embs, actions, state) / 4
        return actions


def main():
    torch.set_num_threads(2)
    torch.manual_seed(82000)
    reference = TinyHead().bfloat16().eval().requires_grad_(False)
    LoRA = lora_class()
    for block in reference.model.transformer_blocks:
        for name in ['to_q','to_v']:
            setattr(block, name, LoRA(getattr(block, name), rank=2))
    original = fingerprint(reference)
    rng = torch.get_rng_state().clone()
    master, contract = build_native_head(reference, initialization='reference', scope='full')
    assert torch.equal(rng, torch.get_rng_state()) and original == fingerprint(reference)
    assert contract['trainable_parameters'] == sum(p.numel() for p in reference.parameters())
    assert all(p.dtype == torch.float32 and p.requires_grad for p in master.parameters())
    assert master.dtype == torch.bfloat16 and next(master.parameters()).dtype == torch.float32
    context = torch.randn(1, 32, 8).bfloat16()
    state = torch.randn(1, 1, 8).bfloat16()
    actions = torch.randn(1, 8, 8).bfloat16()
    mask = torch.ones_like(actions, dtype=torch.float32)
    torch.manual_seed(17)
    a = reference.predict_action(context, state)
    torch.manual_seed(17)
    b = master.predict_action(context, state)
    assert torch.equal(a, b) and a.dtype == b.dtype == torch.bfloat16
    torch.manual_seed(19)
    with torch.no_grad():
        loss_a = reference(context, actions, mask, state)
    torch.manual_seed(19)
    loss_b = master(context, actions, mask, state)
    assert torch.equal(loss_a, loss_b)
    before = fingerprint(master)
    loss_b.backward()  # CPU fixture only; no policy/model optimizer update.
    assert all(p.grad is not None and p.grad.dtype == torch.float32 and torch.isfinite(p.grad).all() for p in master.parameters())
    assert before == fingerprint(master)
    archive = io.BytesIO()
    torch.save(master.state_dict(), archive)
    archive.seek(0)
    restored, _ = build_native_head(reference, initialization='reference', scope='full')
    restored.load_state_dict(torch.load(archive, weights_only=True), strict=True)
    assert fingerprint(master) == fingerprint(restored)
    torch.manual_seed(17)
    assert torch.equal(restored.predict_action(context, state), a)
    baseline, lora_contract = build_native_head(reference, initialization='reference', scope='lora')
    assert baseline is reference and lora_contract['trainable_parameters'] < contract['trainable_parameters']
    try:
        build_native_head(reference, initialization='random', scope='lora')
    except ValueError:
        pass
    else:
        raise AssertionError('Random frozen-base head was admitted')
    fresh, fresh_contract = build_native_head(reference, initialization='random', scope='full', seed=82123)
    fresh2, _ = build_native_head(reference, initialization='random', scope='full', seed=82123)
    fresh3, _ = build_native_head(reference, initialization='random', scope='full', seed=82124)
    assert fingerprint(fresh) == fingerprint(fresh2) != fingerprint(fresh3)
    assert fresh_contract['trainable_parameters'] == contract['trainable_parameters']
    predictor = PredictiveState(video_dim=8, width=8, grid=1, depth=1, heads=2)
    old_expert = StateActionExpert(reference, predictor, video_dim=8)
    expert = ProtocolStateActionExpert(old_expert, master)
    features = {k:torch.randn(1, 4, 8).bfloat16() for k in [8,17,27]}
    with torch.no_grad():
        states_a, context_a = old_expert.memory(features)
        states_b, context_b = expert.memory(features)
    assert torch.equal(states_a,states_b) and torch.equal(context_a,context_b)
    assert context_b.dtype == expert.dtype == torch.bfloat16
    route = ProtocolMultiLayerHead(master, bridge=nn.Identity())
    memories = [context.clone() for _ in range(8)]
    torch.manual_seed(17)
    routed = route.predict_action(memories, state)
    assert torch.equal(a,routed) and route.dtype == torch.bfloat16
    assert route.routing_trace == list(range(8))*4 and route._memories is None
    for handle in route._handles:
        handle.remove()
    assert original == fingerprint(reference)
    result = dict(status='completed_CPU_fixture_contracts', model_evaluated=False,
                  pretrained_C0_weights_loaded=False, GPU_used=False,
                  reference_scope=contract, lora_scope=lora_contract, random_scope=fresh_contract,
                  RNG_preserved_on_build=True, reference_values_unchanged=True,
                  mixed_dtype_forward_and_sampler_exact=True, FP32_master_gradients_finite=True,
                  fixture_state_save_restore_exact=True, random_seed_reproducible=True,
                  random_LoRA_only_rejected=True, predictive32_memory_precision_preserved=True,
                  eight_memory_routes_4steps_verified=True, optimizer_updates=0, new_rollouts=0)
    (BASE/'CPU_fixture_completed.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
    native_architecture()


if __name__ == '__main__':
    main()
