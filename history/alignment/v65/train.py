"""Full clean-data paired action-attention objectives, independently from C0."""
from argparse import ArgumentParser, Namespace
from pathlib import Path
import json
import os
import shutil
import torch
from v33.common import ROOT, SHARED, allocation, digest, now, sha, write
from v34 import safe_storage
from v34.verify_training import same_values
from v36.qualify_training import cpu_copy
from v6 import train as core
from v6.checkpoint import rng
from v6.data import Windows
from v6.storage import checkpoint_destination, link_checkpoint
from v7.train import optimizer
from .common import BASE, ARMS, execution_plan, location
from v64.runtime import Runtime
from v64.update import update, validate


def main():
    parser = ArgumentParser(); parser.add_argument('--arm', required=True, choices=ARMS); parser.add_argument('--target', required=True, type=int, choices=[5000, 10000, 15000, 20000])
    args = parser.parse_args(); allocation(); identity = execution_plan()
    admission = json.loads((BASE / 'preflight_completed.json').read_text())
    assert admission['status'] == 'completed' and admission['execution_plan_sha256'] == identity['identity_sha256']
    arm = args.arm
    target = args.target; start = target - 5000; out = location(arm, target); assert not out.exists()
    resume = None
    if start:
        proof = json.loads((BASE / f'{arm}_endpoint_{start}_verified.json').read_text())
        assert proof['status'] == 'completed' and proof['target'] == start
        resume = Path(proof['checkpoint']); assert sha(resume) == proof['checkpoint_sha256']
    safe_storage.BASE = BASE; safe_storage.storage_check(3_000_000_000)
    torch.set_num_threads(8); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
    original_save, original_load, original_write = core.save, core.load, core.write
    core.BASE = BASE; core.optimizer_for = optimizer
    validation = Windows('validation'); indices = list(range(142)); assert len(validation.episodes) == 71
    reference = [json.loads(x) for x in (ROOT / 'alignment/v64/outputs/csa_smoke16_attempt0/warm_theia/seed0/updates.jsonl').read_text().splitlines()]
    assert len(reference) == 16
    restored_updates = []; saved_steps = {}

    def factory(destination, mode, seed):
        assert Path(destination) == out and mode == 'warm_theia' and seed == 0
        runtime = Runtime(destination, mode, seed)
        runtime.initialization.update(v65_execution_plan_sha256=identity['identity_sha256'])
        write(out / 'initialization.json', runtime.initialization)
        for name in identity['sources']:
            copied = out / 'source_snapshot_main' / name
            copied.parent.mkdir(parents=True, exist_ok=True)
            source = ROOT / name
            if source.resolve().is_relative_to(SHARED.resolve()):
                # Keep pinned binary assets only in Shared; source hashes remain bound.
                copied.symlink_to(source.resolve())
            else:
                shutil.copyfile(source, copied)
        write(out / 'main_execution_plan.json', identity)
        physical = checkpoint_destination(out / 'smoke_actions.npy'); (out / 'smoke_actions.npy').symlink_to(physical)
        predict = runtime.predict_action

        def label_free(current, seed):
            teacher, csa, projector = runtime.teacher, runtime.csa_teacher, runtime.model.alignment_projector
            runtime.teacher, runtime.csa_teacher = None, None
            del runtime.model.alignment_projector
            try:
                result = predict(current, seed)
                assert runtime.teacher is None and runtime.csa_teacher is None and not hasattr(runtime.model, 'alignment_projector')
            finally:
                runtime.teacher, runtime.csa_teacher = teacher, csa
                runtime.model.alignment_projector = projector
            write(out / 'label_free_inference.json', dict(passed=True, teacher_not_called=True,
                  teacher_absent_from_runtime=True, projector_absent_from_model=True))
            return result
        runtime.predict_action = label_free
        return runtime

    def measured_validate(runtime, data, requested):
        return validate(runtime, data, indices if data.split == 'validation' else requested)

    def checked_update(runtime, data, item, index, opt, weight=.1, diagnostic=False):
        row = update(runtime, data, item, index, opt, weight, diagnostic=(index == admission['diagnostic_index_by_start'][str(start)]))
        if not start and index < 16:
            fields = ['sample', 'action_loss', 'alignment_loss', 'video_loss', 'grad_norm', 'attention_loss', 'CSA_attention_KL', 'uniform_attention_KL']
            assert {k: row[k] for k in fields} == {k: reference[index][k] for k in fields}, index
            if index == 15: write(out / 'positive16_prefix_exact.json', dict(passed=True, updates=16))
        if index >= target:
            restored_updates.append(dict(row={k: row[k] for k in ['sample', 'action_loss', 'alignment_loss', 'video_loss', 'grad_norm', 'attention_loss', 'CSA_attention_KL', 'uniform_attention_KL']},
                optimizer=cpu_copy(opt.state_dict()), rng=cpu_copy(rng())))
            if len(restored_updates) == 2:
                assert same_values(restored_updates[0], restored_updates[1])
                write(out / 'all_state_restore.json', dict(passed=True, parameters_exact_in_core=True, optimizer_RNG_nextupdate_exact=True))
        elif (index + 1) % 1000 == 0 and index + 1 not in [target // 2, target]:
            metrics = measured_validate(runtime, validation, indices)
            write(out / f'validation_{index + 1:05d}.json', metrics)
            with (out / 'validation_curve.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(step=index + 1, **{k: v for k, v in metrics.items() if k != 'samples'})) + '\n')
            runtime.reference_cache.clear()
        return row

    def save(path, runtime, opt, step, coverage):
        if step != target and step % 1000: return 0
        if step in saved_steps:
            assert same_values(rng(), saved_steps[step]['rng'])
            return saved_steps[step]['bytes']
        safe_storage.storage_check(300_000_000)
        write(out / 'teacher_training_cost.json', dict(Theia=runtime.teacher.cost(), CSA=runtime.csa_teacher.cost(), feature_disk_writes=0, additional_teacher_loss_only=True))
        size = original_save(path, runtime, opt, step, coverage)
        saved_steps[step] = dict(bytes=size, rng=cpu_copy(rng()))
        return size

    def load(path, runtime, opt=None):
        assert opt is not None
        state = original_load(path, runtime, opt)
        if Path(path).absolute() == (out / 'latest.pt').absolute():
            assert state['step'] == target
        else:
            assert resume is not None and Path(path).absolute() == resume.absolute() and state['step'] == start
            write(out / 'resume_origin.json', dict(step=start, checkpoint=str(path), checkpoint_sha256=sha(path), parameters_optimizer_RNG_restored=True))
            # Validation restores RNG, so it cannot change the continuation's sampling sequence.
            measured = measured_validate(runtime, validation, indices)
            write(out / f'validation_{start:05d}.json', measured)
        return state

    def protocol_write(path, value):
        if path.name == 'protocol.json':
            value.update(validation_indices=indices, validation_specs=[validation.spec(i) for i in indices],
                selection='all71 held-out episodes, fixed25/75percent windows; prelocked20k endpoint',
                v65_execution_plan_sha256=identity['identity_sha256'], start=start, target=target,
                head_lr=1e-5, video_or_method_lr=1e-5, batch_size=1, accumulation=1,
                training='cleanLIBERO10only', independent_C0_first_segment=True, no_qualification_parameter_inheritance=True,
                arm=arm, attention_weight=identity['attention_weight'], teacher_transport='Theia existingreadonlycache; CSA frozen live currentRGB loss-only boundedRAM64', only_method_change='currentRGB-task CSA attentiontarget vs uniform with sameeligibility; originalpoint/action/video losses retained', augmentation=None)
        original_write(path, value)

    core.Runtime, core.update, core.validate = factory, checked_update, measured_validate
    core.save, core.load, core.write = save, load, protocol_write
    core.run(Namespace(label=out.parents[1].name, seed=0, updates=target, resume=str(resume) if resume is not None else None,
        small_fit=False, weight=.1), 'warm_theia')
    assert json.loads((out / 'all_state_restore.json').read_text())['passed']
    physical = (out / 'latest.pt').resolve(); locked = physical.with_name(f'step_{target:05d}_locked.pt')
    assert not locked.exists(); os.link(physical, locked); link_checkpoint(out / locked.name, locked)
    write(out / 'locked_endpoint.json', dict(status='completed', step=target, checkpoint=str(locked), sha256=sha(locked),
        execution_plan_sha256=identity['identity_sha256']))


if __name__ == '__main__':
    main()
