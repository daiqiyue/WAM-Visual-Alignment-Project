"""Actual released action architecture; meaningful hook/position/gradient checks."""
import hashlib
import json
from pathlib import Path
import sys
import torch
from omegaconf import OmegaConf
from .readout import capture, consistency, same_action_noise

BASE = Path(__file__).resolve().parent; ROOT = BASE.parents[1]
sys.path.insert(0, str(ROOT / 'phase1/vendor/DiT4DiT'))
from DiT4DiT.model.modules.action_model.ActionDiT import FlowmatchingActionHead
from v6.readout import MultiLayerActionHead


def main():
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True); torch.manual_seed(6000)
    config = OmegaConf.load(ROOT / 'phase1/assets/mondo-robotics/dit4dit-model/dit4dit_libero/config.yaml')
    native = FlowmatchingActionHead(config).float().eval()
    for p in native.parameters(): p.requires_grad_(False)
    query = native.model.transformer_blocks[0].attn1.to_q.weight
    query.requires_grad_(True)
    head = MultiLayerActionHead(native, torch.nn.Identity()).eval()
    memory = torch.randn(1, 6, 2048); state = torch.randn(1, 1, 16)
    actions = torch.randn(1, 8, 8); mask = torch.zeros_like(actions); mask[:, :, :7] = 1
    torch.manual_seed(81)
    with torch.no_grad(): expected = head([memory] * 8, actions, mask, state, repeats=1)
    expected_rng = torch.get_rng_state().clone()
    torch.manual_seed(81)
    with torch.no_grad(), capture(native) as captured:
        actual = head([memory] * 8, actions, mask, state, repeats=1)
    assert torch.equal(expected, actual) and torch.equal(expected_rng, torch.get_rng_state())
    assert captured.full_shapes == [[1, 9, native.model.inner_dim]] * 8
    assert [list(x.shape) for x in captured.values] == [[1, 8, native.model.inner_dim]] * 8
    assert consistency(captured.values, captured.values).item() == 0
    clean = [memory.detach().clone().requires_grad_(True) for _ in range(8)]
    aug = [(memory + .1 * torch.randn_like(memory)).requires_grad_(True) for _ in range(8)]
    torch.manual_seed(82)
    with capture(native) as clean_read: clean_loss = head(clean, actions, mask, state, repeats=1)
    torch.manual_seed(82)
    with capture(native) as aug_read: augmented_loss = head(aug, actions, mask, state, repeats=1)
    assert same_action_noise(clean_read.action_inputs[0], aug_read.action_inputs[0])
    auxiliary = consistency(aug_read.values, clean_read.values)
    grads = torch.autograd.grad(auxiliary, aug + clean + [query], allow_unused=True)
    assert auxiliary > 0 and all(g is not None and g.norm() > 0 for g in grads[:8])
    assert all(g is None for g in grads[8:16]) and grads[-1].norm() > 0
    blocks = [native.model.transformer_blocks[i] for i in range(0, 16, 2)]
    modules = [native.action_encoder, native.position_embedding] + [b.final_dropout if b.final_dropout is not None else b.attn1 for b in blocks]
    hook_count = lambda: [(len(m._forward_hooks), len(m._forward_pre_hooks)) for m in modules]
    before = hook_count()
    try:
        with capture(native): raise RuntimeError('intentional scope-exit test')
    except RuntimeError: pass
    assert hook_count() == before
    torch.manual_seed(83)
    with torch.no_grad(): original_action = head.predict_action([memory] * 8, state)
    torch.manual_seed(83)
    with torch.no_grad(): repeated_action = head.predict_action([memory] * 8, state)
    assert torch.equal(original_action, repeated_action) and head.routing_trace == list(range(8)) * 4
    result = dict(status='passed_actual_native_head_CPU', CUDA_initialized=torch.cuda.is_initialized(),
        attention_inner_dim=native.model.inner_dim, full_token_count=9, selected_action_tokens=8,
        cross_blocks=list(range(0, 16, 2)), positions=list(range(8)),
        loss_max_difference=float((expected - actual).abs()), hook_RNG_exact=True,
        clean_target_gradient_absent=True, same_noisy_action_input_and_time=True,
        actual_memory_gradient_norms=[float(g.norm()) for g in grads[:8]],
        native_query_parameter_gradient_norm=float(grads[-1].norm()),
        exception_cleanup_passed=True, repeat_inference_exact=True,
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in [BASE / 'readout.py', BASE / 'test_native_cpu.py']})
    assert not result['CUDA_initialized']
    (BASE / 'evidence/cpu_native.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__': main()
