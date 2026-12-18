"""Read-only qualification on fixed clean training windows, without optimizer steps."""
import json
import math
import os
from pathlib import Path
import shutil
import time
import torch

from v6.checkpoint import load
from v6.data import Windows
from v34.common import ROOT, allocation, digest, load_plan, now, sha, write
from v34 import safe_storage
from v34.gradient_probe import comparison, group_name
from v34.probe import parameter_digest
from v34.train import build_runtime
from .projection import inner, project_auxiliary

BASE = ROOT / 'alignment/v35'


def main():
    plan = json.loads((BASE / 'probe_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected, path
    allocation()
    safe_storage.BASE = BASE
    safe_storage.storage_check(100_000_000)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    out = BASE / 'outputs/probe_attempt0'
    out.mkdir(parents=True, exist_ok=False)
    for path in plan['sources']:
        target = out / 'source_snapshot' / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, target)
    write(out / 'plan.json', plan)
    status = dict(status='running', job=os.environ['SLURM_JOB_ID'], observations=0,
                  optimizer_updates=0, rollouts=0, plan_sha256=plan['identity_sha256'])
    write(out / 'status.json', status)
    started = time.monotonic()
    runtime = build_runtime(out, 'cross_view', load_plan('training_plan.json'))
    data = Windows('train')
    parameters = [(name, value) for name, value in runtime.model.named_parameters() if value.requires_grad]
    shared = [index for index, (name, _) in enumerate(parameters) if group_name(name) == 'video_LoRA']
    variables = [value for _, value in parameters]
    checks = []
    for checkpoint in plan['checkpoints']:
        if checkpoint['path'] is not None:
            assert sha(checkpoint['path']) == checkpoint['sha256']
            assert load(checkpoint['path'], runtime)['step'] == checkpoint['step']
        before = parameter_digest(runtime)
        for index, spec in zip(plan['training_indices'], plan['training_specs']):
            assert data.spec(index) == spec
            item = data.get(index)
            runtime.train_mode()
            runtime.model.zero_grad(set_to_none=True)
            target = runtime.teacher.targets(item, data)
            assert not target.requires_grad
            features, mapping = runtime.action_conditioning_pass(item['current'], 100000 + index)
            memories = runtime.memories(features, item['current'])
            torch.manual_seed(500000 + index)
            torch.cuda.manual_seed_all(500000 + index)
            action = runtime.action_loss(memories, item)
            patch = runtime.alignment_loss(features, target, item['future_valid'])
            method = runtime.v34_previous_method
            additional, _ = method.auxiliary(runtime, memories, target, item)
            losses = [action, .1 * patch, method.EXTRA_WEIGHT * additional]
            gradients = [torch.autograd.grad(value, variables, retain_graph=True, allow_unused=True)
                         for value in losses]
            vanilla = torch.autograd.grad(sum(losses), variables, allow_unused=True)
            ga, gx = [[values[i] for i in shared] for values in [gradients[0], gradients[2]]]
            cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
            projected, coefficient = project_auxiliary(ga, gx)
            assert torch.equal(cpu_rng, torch.get_rng_state())
            assert torch.equal(cuda_rng, torch.cuda.get_rng_state())
            before_projection, after_projection = comparison(ga, gx), comparison(ga, projected)
            tolerance = 1e-6 * max(1e-30, after_projection['action_norm'] * after_projection['objective_norm'])
            assert after_projection['dot'] >= -tolerance
            errors, norms = [], []
            for position, reference in enumerate(vanilla):
                if reference is not None:
                    combined = sum(values[position] for values in gradients if values[position] is not None)
                    errors.append((combined - reference).double().square().sum())
                    norms.append(reference.double().square().sum())
            relative_error = math.sqrt(float(sum(errors)) / max(float(sum(norms)), 1e-30))
            assert math.isfinite(relative_error), relative_error
            assert all(value.grad is None for value in variables)
            assert mapping['GT_future_in_condition'] is False
            row = dict(checkpoint_step=checkpoint['step'], index=index, sample=item['key'],
                episode_index=item['episode_index'], task_index=item['task_index'],
                before=before_projection, after=after_projection, coefficient=coefficient,
                vanilla_gradient_reconstruction_relative_error=relative_error,
                projection_extra_rng_draws=0, mapping=mapping,
                action_loss=float(action.detach()), patch_loss=float(patch.detach()),
                auxiliary_loss=float(additional.detach()), auxiliary_weight=method.EXTRA_WEIGHT)
            with (out / 'observations.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            status['observations'] += 1
            write(out / 'status.json', status)
            print(json.dumps(dict(step=checkpoint['step'], index=index, coefficient=coefficient)), flush=True)
            del features, memories, gradients, vanilla, ga, gx, projected, target, action, patch, additional, losses
        assert parameter_digest(runtime) == before
        if checkpoint['path'] is not None:
            assert sha(checkpoint['path']) == checkpoint['sha256']
        checks.append(dict(step=checkpoint['step'], parameters_unchanged=True, parameter_sha256=before))
    status.update(status='completed', checks=checks, elapsed_seconds=time.monotonic() - started)
    write(out / 'status.json', status)


if __name__ == '__main__':
    main()
