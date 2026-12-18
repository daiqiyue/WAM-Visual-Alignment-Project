"""Full C0 parity and gradients for the new branch; strictly zero updates."""
import json
import os
import random
import traceback
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from v33.common import ROOT, SHARED, write, now, sha, allocation
from v6.checkpoint import rng, restore_rng
from v6.data import Windows
from v6.readout import tensor_digest
from v7.runtime import WarmRuntime
from v66_arps.state import PredictiveState, SupervisionHeads
from v66_arps.losses import state_loss
from v67_arps.teacher import Teacher
from v34.verify_training import same_values
from .reader import ParallelPredictiveReader

BASE = ROOT / 'alignment/v89_parallel_predictive_reader/execution_native_prefix_v2'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v89_parallel_predictive_reader/prefix_v2'


def gradient_norm(loss, values):
    grads = torch.autograd.grad(loss, values, retain_graph=True, allow_unused=True)
    assert all(torch.isfinite(g).all() for g in grads if g is not None)
    return sum(float(g.float().square().sum()) for g in grads if g is not None) ** .5


def sample(runtime, memories, item, seed, reader=None, states=None):
    positions = []
    query_lengths = []
    native = runtime.model.action_model.native
    handle = native.position_embedding.register_forward_pre_hook(
        lambda module, args: positions.append(args[0].detach().cpu().tolist()))
    # Observe the unmodified native query sequence as the reference.
    query_handles = []
    for i in range(8):
        def observe_query(module, args, kwargs):
            query = args[0] if args else kwargs['hidden_states']
            query_lengths.append(int(query.shape[1]))
        query_handles.append(native.model.transformer_blocks[2*i].attn1.register_forward_pre_hook(observe_query, with_kwargs=True))
    saved = rng()
    try:
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        state = np.stack([np.sin(item['current'].proprio), np.cos(item['current'].proprio)], axis=-1).reshape(1, 1, -1)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            with reader.routed(states) if reader is not None else nullcontext():
                result = runtime.model.action_model.predict_action(memories, torch.from_numpy(state).cuda().to(native.dtype))
        final_rng = rng()
        assert result.shape == (1, 8, 8) and result.dtype == torch.bfloat16
        assert torch.isfinite(result).all()
        assert positions and all(x == list(range(8)) for x in positions)
        return result.detach(), final_rng, positions, query_lengths
    finally:
        handle.remove()
        for query_handle in query_handles:
            query_handle.remove()
        restore_rng(saved)


def main():
    resources = allocation()
    assert torch.cuda.is_available()
    torch.ones(1, device='cuda').sum().item()
    p = json.loads((BASE / 'GPU_plan.json').read_text())
    for f, expected in p['sources'].items():
        assert sha(f) == expected, f
    assert json.loads((BASE / 'CPU_completed.json').read_text())['status'] == 'completed_CPU_vendor_block_fixture'
    out = ASSETS / ('GPU_' + os.environ['SLURM_JOB_ID'])
    assert not out.exists()
    out.mkdir(parents=True)
    write(BASE / 'GPU_status.json', dict(status='running', GPU_job=os.environ['SLURM_JOB_ID'], phase='loading_C0', optimizer_updates=0))
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark = False
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    rt = WarmRuntime(out / 'runtime', 'warm_baseline', 0, inference=True)
    rt.required_layers = tuple(sorted(set(rt.required_layers) | {8,17,27}))
    rt.model.eval()
    native = rt.model.action_model.native
    base_hash = tensor_digest(rt.model.action_model)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(89000);torch.cuda.manual_seed_all(89000)
        predictor = PredictiveState().cuda().eval()
        heads = SupervisionHeads().cuda().eval()
        dims = [native.model.transformer_blocks[2 * i].dim for i in range(8)]
        reader = ParallelPredictiveReader(dims).cuda().eval()
    train = Windows('train')
    validation = Windows('validation')
    assert not {e['episode_index'] for e in train.episodes} & {e['episode_index'] for e in validation.episodes}
    rows = []
    first = None
    for index in p['train_indices']:
        item = train.get(index)
        features, mapping = rt.action_conditioning_pass(item['current'], 900 + index)
        assert mapping['GT_future_in_condition'] is False
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            memories = rt.memories(features, item['current'])
            states = predictor(features)
        assert states.shape == (1,32,512)
        assert all(torch.equal(m, features[17]) for m in memories)
        before, before_rng, before_positions, before_queries = sample(rt, memories, item, 901 + index)
        if not reader._handles:
            reader.install(native)
        after, after_rng, after_positions, after_queries = sample(rt, memories, item, 901 + index, reader, states)
        assert before.view(torch.uint8).equal(after.view(torch.uint8))
        assert same_values(before_rng, after_rng) and before_positions == after_positions
        assert len(reader.trace) == 32
        assert [r['reader'] for r in reader.trace] == list(range(8)) * 4
        expected_queries = 1 + native.action_horizon  # one actual supplied proprio token
        assert expected_queries == 9
        assert before_queries == after_queries == [expected_queries] * 32
        assert [r['query_length'] for r in reader.trace] == before_queries
        assert all(r['native_memory_tokens'] == 784 for r in reader.trace)
        rows.append(dict(index=index,sample=item['key'],normalized_sampler_bitwise_exact=True,
                         RNG_after_sampler_exact=True, action_positions_exact=True, native_reference_query_lengths=before_queries, routes=reader.trace.copy()))
        if first is None:
            first = item, before.clone()
        print('C0_sampler_exact', index, flush=True)
        del features, memories, states, before, after
    item, initial_sample = first
    rt.e.transformer.train()
    features, mapping = rt.action_conditioning_pass(item['current'], 900)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        memories = rt.memories(features, item['current'])
        states = predictor(features)
    with reader.routed(states):
        action = rt.action_loss(memories, item)
    state_action_grad_zero = gradient_norm(action, [states])
    assert state_action_grad_zero == 0
    output_grad = [gradient_norm(action, [b.output.weight]) for b in reader.branches]
    assert all(x > 0 for x in output_grad)
    saved = rng()
    teacher = Teacher()
    assert same_values(saved, rng())
    targets = teacher.targets(item, train)
    assert same_values(saved, rng())
    current, future, valid, metadata = targets
    with torch.autocast('cuda', dtype=torch.bfloat16):
        predictions = heads(states)
        auxiliary = state_loss(predictions, current, future, valid)['total']
    video_parameters = [v for v in rt.e.transformer.parameters() if v.requires_grad]
    aux_grad = dict(states=gradient_norm(auxiliary, [states]),
                    predictor=gradient_norm(auxiliary, list(predictor.parameters())),
                    video_LoRA=gradient_norm(auxiliary, video_parameters))
    assert all(x > 0 for x in aux_grad.values())
    del action, predictions, auxiliary, memories, states, features
    # A declared synthetic nonzero fixture, not an optimizer update or policy.
    with torch.no_grad():
        for branch in reader.branches:
            branch.output.weight.copy_(torch.linspace(-.001, .001, branch.output.weight.numel(), device='cuda').reshape_as(branch.output.weight))
    features, _ = rt.action_conditioning_pass(item['current'], 900)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        memories = rt.memories(features, item['current'])
        states = predictor(features)
    with reader.routed(states):
        action = rt.action_loss(memories, item)
    opened = dict(states=gradient_norm(action,[states]), predictor=gradient_norm(action,list(predictor.parameters())),
                  video_LoRA=gradient_norm(action,video_parameters))
    assert all(x > 0 for x in opened.values())
    del action, memories, states, features
    with torch.no_grad():
        for branch in reader.branches:
            branch.output.weight.zero_();branch.output.bias.zero_()
    rt.e.transformer.eval()
    features, _ = rt.action_conditioning_pass(item['current'], 900)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        memories = rt.memories(features, item['current']);states = predictor(features)
    restored, _, _, _ = sample(rt, memories, item, 901, reader, states)
    assert restored.view(torch.uint8).equal(initial_sample.view(torch.uint8))
    reader.remove()
    assert tensor_digest(rt.model.action_model) == base_hash
    result = dict(status='completed_full_C0_zero_update_interface',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],
        GPU=torch.cuda.get_device_name(),resources=resources,plan_sha256=sha(BASE/'GPU_plan.json'),
        paired_clean_training_windows=rows,initial_native_memory_all8_equal_H17=True,
        original_C0_weights_unchanged=True, normalized_sampler_positions_RNG_bitwise_exact=True,
        zero_initial_output_projection_action_gradient=output_grad,
        zero_initial_action_to_state_gradient=state_action_grad_zero,
        real_clean_visual_supervision_gradients=aux_grad, real_teacher_metadata=metadata,
        teacher_loss_only=True,innovation_weight=0,
        synthetic_open_branch_action_gradients=opened, synthetic_fixture_restored_to_zero=True,
        final_C0_sampler_exact=True,teacher_cost=teacher.cost(),optimizer_updates=0,new_rollouts=0,
        reader_parameters=sum(v.numel() for v in reader.parameters()),predictor_parameters=sum(v.numel() for v in predictor.parameters()),
        caveats=['Not a trained policy; no control/OOD benefit measured.',
                 'Whole-policy nonzero-optimizer restore and deployed reset/cache still need qualification before training.',
                 'Two predicted future groups retain original near[2,4,6,8]/far[10,12,14,16] teacher mapping; no current group implied.'])
    write(out/'completed.json',result)
    write(BASE/'GPU_completed.json',dict(status=result['status'],result=str(out/'completed.json'),sha256=sha(out/'completed.json')))
    write(BASE/'GPU_status.json',dict(status='completed',GPU_job=os.environ['SLURM_JOB_ID'],optimizer_updates=0,new_rollouts=0))
    print('FULL_C0_ZERO_UPDATE_COMPLETE',flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        write(BASE/'GPU_failure.json',dict(status='failed',GPU_job=os.environ.get('SLURM_JOB_ID'),traceback=traceback.format_exc(),optimizer_updates=0))
        raise
