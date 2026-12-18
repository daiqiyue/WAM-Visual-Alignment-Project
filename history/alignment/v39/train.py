"""New independent paired runs, exact restore and teacher-input separation."""
from argparse import ArgumentParser, Namespace
import json
import os
from pathlib import Path
import shutil

import torch

from v6 import train as core
from v6.checkpoint import rng
from v6.storage import checkpoint_destination, link_checkpoint
from v33.common import ROOT, allocation, digest, sha, write
from v34 import safe_storage
from v34.verify_training import same_values
from v36.qualify_training import cpu_copy
from .runtime import Runtime, BASE, ARMS


def plan():
    value = json.loads((BASE / 'experiment_plan.json').read_text())
    assert value['identity_sha256'] == digest({k: v for k, v in value.items() if k != 'identity_sha256'})
    for path, expected in value['sources'].items():
        assert sha(ROOT / path) == expected, path
    return value


def location(arm, stage):
    return BASE / 'outputs' / f'{stage}_attempt0' / arm / 'seed0'


def main():
    parser = ArgumentParser()
    parser.add_argument('--arm', required=True, choices=ARMS)
    parser.add_argument('--stage', required=True, choices=['smoke16', 'smallfit512', 'train5000'])
    args = parser.parse_args()
    allocation()
    identity = plan()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    safe_storage.BASE = BASE
    safe_storage.storage_check(6_000_000_000 if args.stage != 'train5000' else 12_000_000_000)
    target = {'smoke16': 16, 'smallfit512': 512, 'train5000': 5000}[args.stage]
    small_fit = args.stage == 'smallfit512'
    if args.stage == 'train5000':
        qualification = json.loads((BASE / 'qualification_verified.json').read_text())
        assert qualification['status'] == 'completed' and qualification['both_small_fits_improved']
    out = location(args.arm, args.stage)
    assert not out.exists(), 'Preserve previous results; choose an explicit recovery attempt'
    weight = .1 if args.arm == 'semantic_theia' else 0.
    original_save, original_update, original_write = core.save, core.update, core.write
    original_validate = core.validate
    core.BASE = BASE
    restores, saved_steps, measured = [], {}, set()
    references = None
    if args.stage == 'train5000':
        references = [json.loads(x) for x in (location(args.arm, 'smoke16') / 'updates.jsonl').read_text().splitlines()]
        assert len(references) == 16

    def factory(destination, mode, seed):
        runtime = Runtime(destination, mode, seed)
        runtime.out_for_checks = Path(destination)
        runtime.initialization['v39_plan_sha256'] = identity['identity_sha256']
        write(Path(destination) / 'initialization.json', runtime.initialization)
        write(Path(destination) / 'v39_plan.json', identity)
        for name in identity['sources']:
            destination_source = Path(destination) / 'source_snapshot_complete' / name
            destination_source.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, destination_source)
        physical = checkpoint_destination(Path(destination) / 'smoke_actions.npy')
        (Path(destination) / 'smoke_actions.npy').symlink_to(physical)
        return runtime

    def save(path, runtime, opt, step, coverage):
        if step != target and step % 1000:
            return 0
        if step in saved_steps:
            assert same_values(rng(), saved_steps[step]['rng'])
            return saved_steps[step]['size']
        safe_storage.storage_check(3_000_000_000)
        size = original_save(path, runtime, opt, step, coverage)
        saved_steps[step] = dict(size=size, rng=cpu_copy(rng()))
        return size

    fields = ['sample', 'action_loss', 'alignment_loss', 'video_loss', 'grad_norm']

    def checked_update(runtime, data, item, index, opt, alignment_weight=.1, diagnostic=False):
        if index % 1000 == 0:
            safe_storage.storage_check(5_000_000_000)
        if index == 0:
            runtime.train_mode()
            features, mapping = runtime.action_conditioning_pass(item['current'], 100000)
            memories = runtime.memories(features, item['current'])
            torch.manual_seed(500000); torch.cuda.manual_seed_all(500000)
            action = runtime.action_loss(memories, item)
            p = tuple(runtime.model.alignment_projector.parameters())
            gradients = torch.autograd.grad(action, p, retain_graph=False)
            norm = float(torch.sqrt(sum(g.float().square().sum() for g in gradients)))
            assert norm > 0 and all(torch.isfinite(g).all() for g in gradients)
            write(out / 'action_reads_projector.json', dict(passed=True, action_gradient_projector_norm=norm,
                mapping=mapping, actual_memories=[list(m.shape) for m in memories],
                no_optimizer_update_in_probe=True, no_RGB_teacher_in_action_inputs=True))
            del features, memories, action, gradients
        row = original_update(runtime, data, item, index, opt, alignment_weight, diagnostic)
        if references is not None and index < 16:
            assert {k: row[k] for k in fields} == {k: references[index][k] for k in fields}
            if index == 15:
                write(out / 'qualification_prefix_exact.json', dict(passed=True, updates=16,
                    origin='independent C0 and random actor, not qualification checkpoint'))
        if index >= target:
            restores.append(dict(fields={k: row[k] for k in fields}, optimizer=cpu_copy(opt.state_dict()), rng=cpu_copy(rng())))
            if len(restores) == 2:
                assert same_values(restores[0], restores[1])
                write(out / 'all_state_restore.json', dict(passed=True, optimizer_exact=True, RNG_exact=True,
                    all_losses_exact=True, parameters_exact_checked_by_core=True))
                restores.clear()
        return row

    def validate(runtime, data, indices):
        if args.stage == 'train5000' and data.split == 'validation':
            indices = list(range(2 * len(data.episodes)))
            assert len(indices) == 142
        return original_validate(runtime, data, indices)

    def corrected_write(path, value):
        if path.name == 'protocol.json':
            value.update(v39_plan_sha256=identity['identity_sha256'], alignment_weight=weight,
                action_visible_projector=True, batch_size=1, accumulation=1,
                teacher='frozen Theia CDiV loss only' if weight else 'none',
                new_action_init=True, sampler='native4-step,8-action chunk',
                clean_LIBERO10_only=True, stage=args.stage)
            if args.stage == 'train5000':
                value.update(validation_indices=list(range(142)),
                    validation_specs=[core.Windows('validation').spec(i) for i in range(142)],
                    selection='all71 held-out episodes, two fixed windows each; no Plus score selection')
        original_write(path, value)

    core.Runtime, core.save, core.update, core.validate, core.write = factory, save, checked_update, validate, corrected_write
    core.run(Namespace(label=f'{args.stage}_attempt0', seed=0, updates=target,
        resume=None, small_fit=small_fit, weight=weight), args.arm)
    assert json.loads((out / 'all_state_restore.json').read_text())['passed']
    state = json.loads((out / 'status.json').read_text())
    if small_fit:
        assert state['small_fit']['improved'], state['small_fit']
    physical = (out / 'latest.pt').resolve()
    locked = physical.with_name(f'step_{target:05d}_locked.pt')
    assert not locked.exists()
    os.link(physical, locked)
    link_checkpoint(out / locked.name, locked)
    write(out / 'locked_endpoint.json', dict(status='completed', step=target,
        sha256=sha(locked), path=str(locked), same_inode_as_latest=True,
        source_plan_sha256=identity['identity_sha256']))


if __name__ == '__main__':
    main()
