"""Read-only comparison of shared-parameter gradients at locked checkpoints."""
from argparse import ArgumentParser
import json
import math
import os
from pathlib import Path
import shutil
import time
import torch
from v6.checkpoint import load
from v6.data import Windows
from .common import BASE, ROOT, allocation, digest, load_plan, now, sha, write
from .safe_storage import storage_check
from .train import build_runtime
from .probe import parameter_digest

DIRECTORY = BASE / 'gradient_diagnostic'


def group_name(name):
    if name.startswith('action_model.bridge.'):
        return 'reader'
    if name.startswith('action_model.'):
        return 'action_LoRA'
    if name.startswith('alignment_projector.'):
        return 'projector'
    return 'video_LoRA'


def inner(first, second):
    terms = [(a.double() * b.double()).sum() for a, b in zip(first, second)
             if a is not None and b is not None]
    return float(sum(terms)) if terms else 0.


def comparison(action, other):
    action_norm = math.sqrt(max(0., inner(action, action)))
    other_norm = math.sqrt(max(0., inner(other, other)))
    dot = inner(action, other)
    return dict(action_norm=action_norm, objective_norm=other_norm, dot=dot,
        cosine=dot / (action_norm * other_norm) if action_norm > 0 and other_norm > 0 else None,
        norm_ratio=other_norm / action_norm if action_norm > 0 else None)


def add_gradients(first, second):
    combined = []
    for a, b in zip(first, second):
        if a is None:
            combined.append(b)
        elif b is None:
            combined.append(a)
        else:
            combined.append(a + b)
    return combined


def main():
    parser = ArgumentParser()
    parser.add_argument('--arm', choices=['patch', 'cross_view'], required=True)
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    plan = json.loads((DIRECTORY / 'plan_revision1.json').read_text())
    assert plan['identity_sha256'] == digest({key: value for key, value in plan.items() if key != 'identity_sha256'})
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected
    training_plan = load_plan('training_plan.json')
    assert plan['training_plan_sha256'] == training_plan['identity_sha256']
    allocation()
    storage_check(100_000_000)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    out = DIRECTORY / 'outputs' / args.arm / f'attempt{args.attempt}'
    out.mkdir(parents=True, exist_ok=False)
    snapshot = out / 'source_snapshot'
    snapshot.mkdir()
    for path in plan['sources']:
        target = snapshot / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, target)
    shutil.copyfile(DIRECTORY / 'plan_revision1.json', out / 'plan.json')
    status = dict(status='running', arm=args.arm, job_id=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'], optimizer_updates=0, rollouts=0, observations=0)
    write(out / 'status.json', status)
    started = time.monotonic()
    runtime = build_runtime(out, args.arm, training_plan)
    data = Windows('train')
    parameters = [(name, value) for name, value in runtime.model.named_parameters() if value.requires_grad]
    groups = {name: [index for index, (key, _) in enumerate(parameters) if group_name(key) == name]
              for name in ['video_LoRA', 'reader', 'action_LoRA', 'projector']}
    old_probe = json.loads((BASE / 'probe/result.json').read_text())
    references = {row['index']: row['losses'][0] for row in old_probe['rows'] if row['arm'] == 'patch_2000'}
    checks = []
    for checkpoint in plan['checkpoints'][args.arm]:
        assert sha(checkpoint['path']) == checkpoint['sha256']
        state = load(checkpoint['path'], runtime)
        assert state['step'] == checkpoint['step']
        del state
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
            auxiliary = None
            auxiliary_weight = 0.
            if args.arm == 'cross_view':
                module = runtime.v34_previous_method
                auxiliary, _ = module.auxiliary(runtime, memories, target, item)
                auxiliary_weight = module.EXTRA_WEIGHT
            variables = [value for _, value in parameters] + [features[17]] + list(memories)
            objectives = dict(action=action, patch=.1 * patch,
                              auxiliary=auxiliary_weight * auxiliary if auxiliary is not None else None)
            gradients = {}
            for name, loss in objectives.items():
                gradients[name] = list(torch.autograd.grad(loss, variables, retain_graph=True, allow_unused=True)) if loss is not None else [None] * len(variables)
            losses = dict(action=float(action.detach()), patch=float(patch.detach()),
                          auxiliary=float(auxiliary.detach()) if auxiliary is not None else None)
            feature_comparisons = {}
            for location, indices in [('H17', [len(parameters)]), ('all_eight_memories', list(range(len(parameters) + 1, len(variables))))]:
                feature_comparisons[location] = {name: comparison([gradients['action'][i] for i in indices],
                    [gradients[name][i] for i in indices]) for name in ['patch', 'auxiliary']}
            legacy_comparison = None
            if args.arm == 'patch' and checkpoint['step'] == 2000:
                reference = references[index]
                legacy_comparison = dict(prior_probe_job=6992585, prior_gpu='H200',
                    current_gpu=torch.cuda.get_device_name(),
                    action_reference=reference['action_loss'], patch_reference=reference['uniform_loss'],
                    action_difference=losses['action'] - reference['action_loss'],
                    patch_difference=losses['patch'] - reference['uniform_loss'],
                    H17_cosine_reference=reference['action_uniform_gradient_cosine'],
                    H17_cosine_difference=feature_comparisons['H17']['patch']['cosine'] - reference['action_uniform_gradient_cosine'])
            gradients = {name: values[:len(parameters)] for name, values in gradients.items()}
            del features, memories, variables, target, action, patch, auxiliary, objectives
            video = None
            gradients['video'] = [None] * len(parameters)
            if bool(item['future_valid'].all()):
                video = runtime.video_training_pass(item['current'], item['future_rgb'], 110000 + index)
                gradients['video'] = list(torch.autograd.grad(video, [value for _, value in parameters], allow_unused=True))
            losses['video'] = float(video.detach()) if video is not None else None
            gradients['alignment_sum'] = add_gradients(gradients['patch'], gradients['auxiliary'])
            gradients['all_non_action'] = add_gradients(gradients['alignment_sum'], gradients['video'])
            measured = {}
            for group, indices in groups.items():
                measured[group] = {name: comparison([gradients['action'][i] for i in indices],
                    [gradients[name][i] for i in indices])
                    for name in ['patch', 'auxiliary', 'alignment_sum', 'video', 'all_non_action']}
            assert measured['action_LoRA']['alignment_sum']['objective_norm'] == 0
            assert all(value.grad is None for _, value in parameters)
            row = dict(arm=args.arm, step=checkpoint['step'], index=index, sample=item['key'],
                task_index=item['task_index'], episode_index=item['episode_index'], losses=losses,
                patch_weight=.1, auxiliary_weight=auxiliary_weight, feature_gradients=feature_comparisons,
                parameter_gradients=measured, mapping=mapping,
                gradient_scope='before clipping and AdamW preconditioning', future_valid=item['future_valid'].tolist(),
                legacy_reference_comparison=legacy_comparison)
            with (out / 'observations.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            status['observations'] += 1
            write(out / 'status.json', status)
            print(json.dumps(dict(arm=args.arm, checkpoint_step=checkpoint['step'], index=index)), flush=True)
            del gradients, video
        after = parameter_digest(runtime)
        assert before == after and sha(checkpoint['path']) == checkpoint['sha256']
        checks.append(dict(step=checkpoint['step'], trainable_parameter_sha256=before,
                           trainable_parameters_unchanged=True, checkpoint_file_unchanged=True))
    status.update(status='completed', parameter_checks=checks, elapsed_seconds=time.monotonic() - started,
                  windows_per_checkpoint=20, unique_episodes=len({item['episode_index'] for item in plan['training_specs']}))
    write(out / 'status.json', status)


if __name__ == '__main__':
    main()
