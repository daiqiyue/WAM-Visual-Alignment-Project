"""Explicit head scope in existing policy interfaces, preserving their methods.

Construct this before checkpoint loading. Historical v67/v72 checkpoint keys are
not compatible with a full wrapper: never silently partially load those keys.
"""
from pathlib import Path
import copy
import torch
from v33.common import ROOT, sha, write
from v6.checkpoint import rng
from v6.readout import tensor_digest
from v34.verify_training import same_values
from v66_arps.state import StateActionExpert
from v7.readout import WarmHead
from v82_action_head_contract.head import (
    build_native_head, ProtocolStateActionExpert, ProtocolMultiLayerHead)

SOURCES = (
    'alignment/v83_policy_head_integration/integration.py',
    'alignment/v83_policy_head_integration/checkpoint.py',
    'alignment/v82_action_head_contract/head.py',
    'alignment/v67_arps/runtime.py', 'alignment/v66_arps/state.py',
    'alignment/v72_native_anchor/core.py', 'alignment/v7/runtime.py',
    'alignment/v7/readout.py', 'alignment/v6/runtime.py',
    'alignment/v6/readout.py', 'alignment/v6/data.py',
    'alignment/v3/runtime.py', 'alignment/src/runtime.py',
    'phase1/vendor/DiT4DiT/DiT4DiT/model/modules/action_model/ActionDiT.py',
    'phase1/vendor/DiT4DiT/DiT4DiT/model/modules/action_model/flow_matching_head/cross_attention_dit.py',
)


def source_identity():
    return {name: sha(ROOT/name) for name in SOURCES}


def upgrade(runtime, *, initialization, scope='full', head_seed=0, output=None):
    """Install full reference/fresh head, retaining the original interface.

    No optimizer, update, teacher, memory redesign or sampler is introduced.
    Old learned32 assert-only observers are removed; the eight native784 routing
    hooks are replaced by the same original route implementation, not doubled.
    """
    if hasattr(runtime, 'head_scope_contract'):
        raise ValueError('Policy already has an explicit head contract')
    if scope != 'full':
        raise ValueError('Keep historical LoRA runtime unchanged; integration is for full scope')
    old = runtime.model.action_model
    if isinstance(old, StateActionExpert):
        interface = 'learned32'
        count = 32
    elif isinstance(old, WarmHead):
        interface = 'native784_residual8'
        count = 784
    else:
        raise TypeError(type(old))
    original_initialization = copy.deepcopy(runtime.initialization)
    before_rng = rng()
    original_native_sha = tensor_digest(old.native)
    # Hooks attach to native, so remove before cloning as required by v82.
    for handle in getattr(runtime, '_observers', []):
        handle.remove()
    if hasattr(runtime, '_observers'):
        runtime._observers = []
    for handle in getattr(old, '_handles', []):
        handle.remove()
    if hasattr(old, '_handles'):
        old._handles = []
    native, contract = build_native_head(old.native, initialization=initialization,
                                         scope=scope, seed=head_seed)
    if interface == 'learned32':
        head = ProtocolStateActionExpert(old, native)
    else:
        head = ProtocolMultiLayerHead(native, old.bridge)
    runtime.model.action_model = head
    runtime.model.eval()
    assert same_values(before_rng, rng()), 'Wrapping/construction must preserve all RNG states'
    assert all(p.requires_grad and p.dtype == torch.float32 for p in native.parameters())
    # Other frozen modules stay frozen. No inference-only teacher is introduced.
    if hasattr(runtime.model, 'anchor_readout'):
        assert not any(p.requires_grad for p in runtime.model.anchor_readout.parameters())
    active = {n:p for n,p in runtime.model.named_parameters() if p.requires_grad}
    assert sum(p.numel() for n,p in active.items() if n.startswith('action_model.native.')) == 163548680
    runtime.head_scope_contract = dict(
        version=1, interface=interface, memory_tokens=count,
        head=contract, original_native_sha256=original_native_sha,
        original_sampler_and_normalization=True, future_noise_slots_retained=True,
        initialization_changes_only_head=(initialization == 'random'),
        trainable_parameters=sum(p.numel() for p in active.values()),
        trainable_parameters_by_group={
            group:sum(p.numel() for n,p in active.items() if n.startswith(prefix))
            for group,prefix in [('native_head','action_model.native.'),
                                  ('readout_or_predictor','action_model.bridge.'),
                                  ('state_predictor','action_model.predictor.'),
                                  ('state_projection','action_model.memory_projection.')]},
        teacher_in_policy_input=False, innovation_weight=0)
    runtime.initialization = dict(
        version='v83_full_head', base_initialization=original_initialization,
        head_scope_contract=copy.deepcopy(runtime.head_scope_contract),
        sources=source_identity(), C0_prior='released C0 saw libero_all',
        posttraining='clean LIBERO-10 only; 308 train / 71 disjoint validation episodes')
    if output is not None:
        write(Path(output)/'initialization_v83.json', runtime.initialization)
    return runtime.head_scope_contract


def optimizer(runtime):
    """Same existing AdamW settings; requires an explicitly full head."""
    assert runtime.head_scope_contract['head']['scope'] == 'full'
    active = [p for p in runtime.model.parameters() if p.requires_grad]
    return torch.optim.AdamW(active, lr=1e-5, betas=(.9,.95), weight_decay=1e-8)
