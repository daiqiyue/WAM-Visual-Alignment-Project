"""Compute new feature statistics only; no gradients, optimizer or rollout."""
import argparse
import json
import os
import time
from .common import HERE, gate


def run():
    import numpy as np
    import torch
    from v6.runtime import write
    from v6.checkpoint import load
    from v16.data import Windows
    from v21.data import AugmentedCache
    from v8.augmentation import augment_current
    from v25.train import runtime_factory
    from v20.retry1.state_audit import exact
    training, old, plan, binding = gate()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    out = HERE / 'outputs/fixed1x5000'
    out.mkdir(exist_ok=False)
    write(out / 'status.json', dict(status='running', GPU_job=os.environ['SLURM_JOB_ID']))
    runtime, optimizer = runtime_factory(out, old, training)
    del optimizer
    payload = load(binding['checkpoint'], runtime)
    assert payload['step'] == 5000
    named = [(n,p) for n,p in runtime.model.named_parameters() if p.requires_grad]
    assert len(named) == 342
    original = {n:p.detach().cpu().clone() for n,p in named}
    assert exact(original, payload['parameters'])
    del payload
    versions = {n:p._version for n,p in runtime.model.named_parameters()}
    data, cache = Windows('validation'), AugmentedCache(True)
    started = time.monotonic()
    rows = []
    runtime.model.eval()
    runtime.e.transformer.eval()
    with torch.no_grad():
        for index in plan['validation_indices']:
            item = data.get(index)
            current = item['current']
            for domain in plan['domains']:
                if domain == 'background':
                    augmented, metadata = augment_current(item['background_current'], 1900000+index)
                else:
                    augmented, metadata = cache.get(item, validation=True)
                memories_pair = []
                mappings = []
                for observation in [current, augmented]:
                    features, mapping = runtime.action_conditioning_pass(observation, 900+index)
                    memories = runtime.memories(features, observation)
                    assert len(memories) == 8 and all(m.shape == (1,784,2048) for m in memories)
                    memories_pair.append([m.float() for m in memories])
                    mappings.append(mapping)
                    del features, memories
                assert mappings[0] == mappings[1]
                layer_statistics = []
                for layer, (clean, aug) in enumerate(zip(*memories_pair)):
                    delta = (aug-clean).reshape(1,2,14,28,2048)
                    groups = torch.stack([delta[:,t,:,v*14:(v+1)*14].mean((1,2))
                                          for t in range(2) for v in range(2)], dim=1)
                    global_mean = groups.mean(1)
                    # Reduction order changes FP32 rounding; compare at a numeric tolerance.
                    assert torch.allclose(global_mean, delta.mean((1,2,3)), rtol=2e-5, atol=2e-6)
                    patch = float(delta.square().mean())
                    group = float(groups.square().mean())
                    pooled = float(global_mean.square().mean())
                    assert patch >= group-1e-6 and group >= pooled-1e-6
                    ratio = pooled/group if group else None
                    ln = runtime.model.domain_alignment_head.network[0]
                    clean_grid, aug_grid = [m.reshape(1,2,14,28,2048) for m in [clean,aug]]
                    clean_groups = torch.stack([clean_grid[:,t,:,v*14:(v+1)*14].mean((1,2))
                                                for t in range(2) for v in range(2)], dim=1)
                    aug_groups = torch.stack([aug_grid[:,t,:,v*14:(v+1)*14].mean((1,2))
                                              for t in range(2) for v in range(2)], dim=1)
                    global_ln_delta = ln(aug.mean(1))-ln(clean.mean(1))
                    group_ln_delta = ln(aug_groups)-ln(clean_groups)
                    layer_statistics.append(dict(memory_index=layer, patch_delta_energy=patch,
                        group_delta_energy=group, global_delta_energy=pooled,
                        global_to_group=ratio, group_to_patch=group/patch if patch else None,
                        cross_group_normalized=4*ratio-1 if ratio is not None else None,
                        per_group_energy=groups.square().mean((0,2)).cpu().tolist(),
                        actual_global_LN_delta_energy=float(global_ln_delta.square().mean()),
                        alternative_group_LN_delta_energy=float(group_ln_delta.square().mean()),
                        actual_global_LN_clean_energy=float(ln(clean.mean(1)).square().mean())))
                row = dict(sample=item['key'], validation_index=index, task_index=item['task_index'],
                    episode_index=item['episode_index'], domain=domain, augmentation=metadata,
                    mapping=mappings[0], layer_statistics=layer_statistics,
                    paired_current_RGB_only_and_same_future_noise=True)
                rows.append(row)
                with (out / 'raw.jsonl').open('a') as stream:
                    stream.write(json.dumps(row)+'\n')
                print(dict(sample=item['key'], domain=domain, pairs=len(rows)), flush=True)
                del memories_pair, layer_statistics, clean, aug, delta, groups, global_mean
    assert len(rows) == 40 and len({r['episode_index'] for r in rows}) == 10
    assert exact(original, {n:p.detach().cpu() for n,p in named})
    assert versions == {n:p._version for n,p in runtime.model.named_parameters()}
    assert all(p.grad is None for _,p in named)
    write(out / 'status.json', dict(status='completed_readonly_pooling_probe',
        GPU_job=os.environ['SLURM_JOB_ID'], plan_sha256=plan['identity_sha256'],
        checkpoint_sha256=binding['checkpoint_sha256'], checkpoint_step=5000, pairs=40,
        actual342_restore_and_nonmutation=True, all_parameter_versions_unchanged=True,
        no_grad_buffers=True, new_optimizer_updates=0, new_rollouts=0,
        elapsed_model_seconds=time.monotonic()-started, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        full_hidden_states_saved=False, goal_achieved=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    gate()
    from v21.resource import allocation
    allocation()
    if args.check_only:
        print('Read-only fixed-checkpoint and original validation-source qualification passed')
        return
    run()


if __name__ == '__main__':
    main()
