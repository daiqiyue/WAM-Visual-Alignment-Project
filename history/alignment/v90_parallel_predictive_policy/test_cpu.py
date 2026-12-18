"""Test full-head wrapper/scoping with an explicit small fixture, not C0."""
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from v66_arps.state import PredictiveState
from v89_parallel_predictive_reader.reader import ParallelPredictiveReader
from .runtime import PredictiveActionExpert, NativeStateMemory

BASE = Path(__file__).resolve().parent


class AttentionFixture(nn.Module):
    def forward(self, hidden_states, encoder_hidden_states=None):
        return hidden_states*.9 + encoder_hidden_states.mean(1,keepdim=True)[...,:8]*.1


class NativeFixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.config = SimpleNamespace(interleave_self_attention=True)
        self.model.transformer_blocks = nn.ModuleList()
        for _ in range(16):
            block = nn.Module();block.attn1=AttentionFixture();self.model.transformer_blocks.append(block)
    @property
    def dtype(self):
        return torch.float32


class BridgeFixture(nn.Module):
    def forward(self, features):
        return [features[17] for _ in range(8)]


class WarmFixture(nn.Module):
    def __init__(self):
        super().__init__();self.native=NativeFixture();self.bridge=BridgeFixture()
    def call(self, memories, state):
        q = torch.cat([state[...,:8],torch.ones(state.shape[0],8,8)],dim=1)
        for i in range(8):
            q = self.native.model.transformer_blocks[2*i].attn1(q,encoder_hidden_states=memories[i])
        return q[:,-8:]
    def forward(self, memories, actions, mask, state, repeats=4):
        return self.call([m.repeat(repeats,1,1) for m in memories],state.repeat(repeats,1,1)).square().mean()
    def predict_action(self, memories, state):
        result = None
        for _ in range(4):
            result = self.call(memories,state)
        return result


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(4);torch.manual_seed(90000)
    base=WarmFixture();features={k:torch.randn(2,784,2048) for k in [8,17,27]}
    state=torch.randn(2,1,16)
    expected=base.predict_action(base.bridge(features),state)
    expert=PredictiveActionExpert(base,PredictiveState(),ParallelPredictiveReader([8]*8,width=32,heads=4))
    rng=torch.get_rng_state().clone()
    memory=expert.memory(features)
    assert isinstance(memory,NativeStateMemory) and memory.states.shape==(2,32,512)
    assert all(m.data_ptr()==features[17].data_ptr() for m in memory.native)
    result=expert.predict_action(memory,state)
    assert torch.equal(expected,result) and torch.equal(rng,torch.get_rng_state())
    assert expert.routing_trace==list(range(8))*4
    assert expert.reader._states is None
    loss=expert(memory,torch.zeros(2,8,8),torch.ones(2,8,8),state,repeats=4)
    assert all(r['query_batch']==8 and r['query_length']==9 for r in expert.reader.trace)
    loss.backward()
    assert all(b.output.weight.grad is not None and float(b.output.weight.grad.norm())>0 for b in expert.reader.branches)
    assert expert.reader._states is None
    assert not any(n.startswith('native.') or n.startswith('bridge.') for n,_ in expert.named_parameters())
    stream=io.BytesIO();torch.save(expert.state_dict(),stream);stream.seek(0)
    expert.load_state_dict(torch.load(stream,weights_only=True),strict=True)
    assert torch.equal(result,expert.predict_action(memory,state))
    try:expert.memory({'future_rgb':features[17]})
    except AssertionError:pass
    else:raise AssertionError('Action-facing memory accepted an item/teacher dictionary')
    expert.reader.remove()
    r=dict(status='completed_CPU_policy_wrapper_fixture',CPU_job=os.environ.get('SLURM_JOB_ID'),
        actual_PredictiveState_used=True,original_memory_storage_preserved=True,
        zero_output_same_as_fixture_reference=True,additional_RNG_consumption=False,
        all8readers_4samplersteps=True,full_batch_repeat4_order=True,all8output_weight_gradients=True,
        scope_cleared_after_forward_and_sample=True,registered_parameters_not_duplicated=True,
        wrapper_serialization_exact=True,action_input_rejects_item_teacher_dict=True,
        optimizer_updates=0,new_rollouts=0,full_C0_Runtime_constructor_tested=False,
        limits='Explicit small fake native head; original real-block/C0 tests are separately in v89. No nonzero optimizer restore or policy training.')
    (BASE/'CPU_completed.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)


if __name__=='__main__':main()
