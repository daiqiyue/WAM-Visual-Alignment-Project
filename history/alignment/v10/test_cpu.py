"""Exercise the real inherited loss and bridge on CPU, without model loading."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import warnings

import numpy as np
import torch
from torch import nn

from v6.readout import LAYERS
from v7.readout import ResidualBridge
from .runtime import WarmRuntime

BASE = Path(__file__).resolve().parent


def main():
    torch.set_num_threads(1)
    torch.manual_seed(314)
    assert not torch.cuda.is_available() and not torch.cuda.is_initialized()
    # CPU tensors deliberately bypass __init__: no Cosmos/Theia checkpoint,
    # device transfer, or simulator is created for this mathematical test.
    runtime = object.__new__(WarmRuntime)
    runtime.model = SimpleNamespace(alignment_projector=nn.Sequential(
        nn.LayerNorm(2048), nn.Linear(2048, 768)))
    features = {i: torch.randn(1, 784, 2048, requires_grad=True)
                for i in sorted(set(LAYERS) | {17})}
    identities = {i: id(x) for i, x in features.items()}
    values = {i: x.detach().clone() for i, x in features.items()}
    target = torch.randn(1, 784, 768)
    bridge = ResidualBridge()
    before = [x.detach().clone() for x in bridge(features)]
    assert all(torch.equal(x, features[17]) for x in before)
    checks = []
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='User provided device_type of.*cuda.*')
        for layer in [8, 17]:
            for future_valid in [True, False]:
                runtime.teacher_alignment_layer = layer
                runtime.model.alignment_projector.zero_grad(set_to_none=True)
                for x in features.values():
                    x.grad = None
                loss = runtime.alignment_loss(features, target,
                    np.array([future_valid, True, True, True]))
                assert torch.isfinite(loss)
                loss.backward()
                assert features[layer].grad is not None and features[layer].grad.abs().sum() > 0
                assert all(x.grad is None for i, x in features.items() if i != layer)
                assert features[layer].grad[:, :392].abs().sum() > 0
                if future_valid:
                    assert features[layer].grad[:, 392:].abs().sum() > 0
                else:
                    assert torch.count_nonzero(features[layer].grad[:, 392:]) == 0
                assert target.grad is None
                assert all(id(features[i]) == identities[i] and torch.equal(features[i], values[i])
                           for i in features)
                after = bridge(features)
                assert all(torch.equal(a, b) for a, b in zip(before, after))
                checks.append(dict(layer=layer, valid_future=future_valid,
                    gradient_selected_layer_only=True, original_features_unmodified=True,
                    action_memory_inputs_unchanged=True, original_future_mask_preserved=True))
        # With equal-valued source tensors, the original loss is bit-identical;
        # this isolates source-layer selection from the loss implementation.
        equal = dict(features)
        equal[17] = features[8]
        runtime.teacher_alignment_layer = 8
        a = runtime.alignment_loss(equal, target, np.ones(4, dtype=bool))
        runtime.teacher_alignment_layer = 17
        b = runtime.alignment_loss(equal, target, np.ones(4, dtype=bool))
        assert torch.equal(a, b)
    assert not torch.cuda.is_initialized()
    result = dict(status='passed_CPU_actual_loss_and_bridge', checks=checks,
        equal_source_loss_bit_exact=True, CUDA_initialized=False,
        actual_pretrained_models_loaded=False, new_training_updates=0,
        new_policy_rollouts=0, native_GPU_parity='not_run',
        full_teacher_extraction_gradient_test='not_run',
        scope='CPU mathematical routing/mask checks; not a GPU training or control result',
        source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in [Path(__file__), BASE/'runtime.py']})
    (BASE/'evidence/cpu_checks.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
