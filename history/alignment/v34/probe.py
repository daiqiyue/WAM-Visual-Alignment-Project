"""Read-only, training-window diagnosis before choosing an alignment update."""
import hashlib
import json
import time
import numpy as np
import torch

from v6.checkpoint import load
from v6.data import Windows
from v10.runtime import WarmRuntime
from .common import ASSETS, BASE, allocation, load_plan, sha, storage_check, write
from .losses import patch_loss, sensitivity_weights, view_groups


def parameter_digest(runtime):
    result = hashlib.sha256()
    for name, value in runtime.model.named_parameters():
        if value.requires_grad:
            result.update(name.encode())
            result.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def correlation(first, second):
    a = first.flatten().double() - first.double().mean()
    b = second.flatten().double() - second.double().mean()
    denominator = a.norm() * b.norm()
    return float((a @ b) / denominator) if float(denominator) > 0 else None


def cosine(first, second):
    a, b = first.flatten().double(), second.flatten().double()
    denominator = a.norm() * b.norm()
    return float((a @ b) / denominator) if float(denominator) > 0 else None


def main():
    plan = load_plan('probe_plan.json')
    allocation()
    storage_check(500_000_000)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    output = BASE / 'probe'
    output.mkdir(parents=True, exist_ok=True)
    assert not (output / 'result.json').exists()
    assets = ASSETS / 'probe'
    assets.mkdir(parents=True, exist_ok=True)
    runtime = WarmRuntime(output, 'warm_theia', 0, alignment_layer=17)
    data = Windows('train')
    rows = []
    started = time.monotonic()
    parameter_checks = {}
    for arm in ['C0', 'patch_2000']:
        if arm == 'patch_2000':
            checkpoint = plan['checkpoint']
            assert sha(checkpoint['path']) == checkpoint['sha256']
            load(checkpoint['path'], runtime)
        before = parameter_digest(runtime)
        for index in plan['training_indices']:
            item = data.get(index)
            runtime.train_mode()
            target = runtime.teacher.targets(item, data)
            features, mapping = runtime.action_conditioning_pass(item['current'], 100000 + index)
            memories = runtime.memories(features, item['current'])
            variants = []
            for offset in [0, 1000000]:
                torch.manual_seed(500000 + index + offset)
                torch.cuda.manual_seed_all(500000 + index + offset)
                action = runtime.action_loss(memories, item)
                weights, scores = sensitivity_weights(action, memories)
                assert (scores.sum(dim=-1) > 0).all(), 'Nonzero action sensitivity required for every time/view'
                uniform = runtime.alignment_loss(features, target, item['future_valid'])
                identity = patch_loss(runtime, features, target, item['future_valid'], torch.ones_like(weights))
                assert torch.equal(uniform, identity), (float(uniform), float(identity))
                weighted = patch_loss(runtime, features, target, item['future_valid'], weights)
                action_gradient = torch.autograd.grad(action, features[17], retain_graph=True)[0].float()
                uniform_gradient = torch.autograd.grad(.1 * uniform, features[17], retain_graph=True)[0].float()
                weighted_gradient = torch.autograd.grad(.1 * weighted, features[17], retain_graph=True)[0].float()
                variants.append(dict(weights=weights.detach().cpu(), scores=scores.detach().cpu(),
                    action_loss=float(action.detach()), uniform_loss=float(uniform.detach()),
                    weighted_loss=float(weighted.detach()), action_H17_gradient_norm=float(action_gradient.norm()),
                    uniform_H17_gradient_norm=float(uniform_gradient.norm()),
                    weighted_H17_gradient_norm=float(weighted_gradient.norm()),
                    action_uniform_gradient_cosine=cosine(action_gradient, uniform_gradient),
                    action_weighted_gradient_cosine=cosine(action_gradient, weighted_gradient)))
            first, second = variants
            group_rows = []
            for moment in range(2):
                for view in range(2):
                    a = first['scores'][0, moment, view]
                    b = second['scores'][0, moment, view]
                    probabilities = a / a.sum().clamp_min(1e-30)
                    entropy = float(-(probabilities * probabilities.clamp_min(1e-30).log()).sum() / np.log(196))
                    top_a = set(a.topk(39).indices.tolist())
                    top_b = set(b.topk(39).indices.tolist())
                    group_rows.append(dict(time=moment, view=view, noise_correlation=correlation(a, b),
                        normalized_entropy=entropy, top20_mass=float(probabilities.topk(39).values.sum()),
                        top20_overlap=len(top_a & top_b) / 39,
                        weight_min=float(view_groups(first['weights'])[0, moment, view].min()),
                        weight_max=float(view_groups(first['weights'])[0, moment, view].max())))
            np.savez_compressed(assets / f'{arm}_{index:03d}.npz',
                weights0=first['weights'].numpy(), weights1=second['weights'].numpy(),
                scores0=first['scores'].numpy(), scores1=second['scores'].numpy(),
                image=item['current'].image, wrist_image=item['current'].wrist_image)
            row = dict(arm=arm, index=index, sample=item['key'], task_index=item['task_index'],
                       groups=group_rows, mapping=mapping,
                       losses=[{k: v for k, v in variant.items() if k not in ['weights', 'scores']} for variant in variants])
            rows.append(row)
            write(output / 'partial.json', dict(status='running', rows=rows))
            print(json.dumps(dict(arm=arm, index=index, sample=item['key'])), flush=True)
            del features, memories, target, action, weighted, uniform, identity
        parameter_checks[arm] = dict(before=before, after=parameter_digest(runtime))
        assert parameter_checks[arm]['before'] == parameter_checks[arm]['after']
    groups = [group for row in rows for group in row['groups']]
    median_correlation = float(np.median([g['noise_correlation'] for g in groups if g['noise_correlation'] is not None]))
    median_entropy = float(np.median([g['normalized_entropy'] for g in groups]))
    eligible = median_correlation >= .5 and median_entropy < .995
    write(output / 'result.json', dict(status='completed', plan_sha256=plan['identity_sha256'], rows=rows,
        parameters_unchanged=parameter_checks, optimizer_updates=0, rollouts=0,
        median_noise_correlation=median_correlation, median_normalized_entropy=median_entropy,
        numerical_feasibility=eligible, elapsed_seconds=time.monotonic() - started,
        interpretation='Sensitivity is a local loss derivative, with no object/causal relevance guarantee. Feasibility permits a controlled trial only.'))
    storage_check()


if __name__ == '__main__':
    main()
