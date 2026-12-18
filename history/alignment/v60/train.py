"""Independent-C0 16-update and four-window512 qualification, never main training."""
from argparse import ArgumentParser, Namespace
from pathlib import Path
import json
import os
import shutil
import torch
from v6 import train as core
from v6.checkpoint import rng
from v6.storage import checkpoint_destination, link_checkpoint
from v7.train import optimizer
from v34 import safe_storage
from v34.verify_training import same_values
from v36.qualify_training import cpu_copy
from .common import ARMS, ROOT, BASE, location, plan, sha, write
from .runtime import Runtime
from .update import update, validate as actual_validate


def main():
    parser = ArgumentParser()
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--stage', choices=['smoke16', 'smallfit512'], required=True)
    args = parser.parse_args()
    from v33.common import allocation
    allocation()
    identity = plan()
    gate = json.loads((BASE / 'preflight_completed.json').read_text())
    assert gate['status'] == 'completed' and gate['plan_sha256'] == identity['identity_sha256']
    if args.stage == 'smallfit512':
        for arm in ARMS:
            proof = json.loads((BASE / f'{arm}_smoke16_verified.json').read_text())
            assert proof['status'] == 'completed' and proof['plan_sha256'] == identity['identity_sha256']
    target = 16 if args.stage == 'smoke16' else 512
    out = location(args.arm, args.stage)
    assert not out.exists()
    safe_storage.BASE = BASE
    safe_storage.storage_check(1_500_000_000)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    original_save, original_load, original_write = core.save, core.load, core.write
    core.BASE, core.optimizer_for = BASE, optimizer
    captures = []
    reference = [json.loads(s) for s in Path(identity['control_prefix']).read_text().splitlines()]
    assert len(reference) == 16

    def factory(destination, mode, seed):
        assert Path(destination) == out and mode == 'warm_theia' and seed == 0
        runtime = Runtime(destination, mode, seed, arm=args.arm)
        for relative in identity['sources']:
            path = out / 'source_snapshot_complete' / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, path)
        physical = checkpoint_destination(out / 'smoke_actions.npy')
        (out / 'smoke_actions.npy').symlink_to(physical)
        predict = runtime.predict_action

        def label_free(current, seed):
            teacher, projector = runtime.teacher, runtime.model.alignment_projector
            calibration = runtime.geometry_calibrations
            runtime.geometry_calibrations = None
            runtime.teacher = None
            del runtime.model.alignment_projector
            try:
                value = predict(current, seed)
                assert runtime.geometry_calibrations is None
                assert runtime.teacher is None and not hasattr(runtime.model, 'alignment_projector')
            finally:
                runtime.geometry_calibrations = calibration
                runtime.teacher = teacher
                runtime.model.alignment_projector = projector
            write(out / 'label_free_inference.json', dict(passed=True,
                  teacher_absent_from_runtime=True, loss_projector_absent_from_model=True,
                  geometry_calibration_absent_during_inference=True,
                  no_attention_capture_installed_by_runtime=True))
            return value
        runtime.predict_action = label_free
        return runtime

    def checked_update(runtime, data, item, index, opt, weight=.1, diagnostic=False):
        row = update(runtime, data, item, index, opt, weight, diagnostic)
        fields = ['sample', 'action_loss', 'alignment_loss', 'video_loss', 'grad_norm']
        if args.arm == 'point_control' and args.stage == 'smoke16' and index < 16:
            assert {k: row[k] for k in fields} == {k: reference[index][k] for k in fields}, index
            if index == 15:
                write(out / 'cached_control_prefix_exact.json', dict(passed=True, updates=16,
                       source=identity['control_prefix']))
        if index >= target:
            compared = fields + (['attention_loss', 'geometric_attention_KL', 'uniform_attention_KL']
                                 if args.arm != 'point_control' else [])
            captures.append(dict(row={k: row[k] for k in compared},
                                 optimizer=cpu_copy(opt.state_dict()), rng=cpu_copy(rng())))
            if len(captures) == 2:
                assert same_values(captures[0], captures[1])
                write(out / 'all_state_restore.json', dict(passed=True,
                      optimizer_RNG_nextupdate_exact=True, attention_loss_restore_exact=True,
                      all_parameters_checked_by_core=True))
        return row

    def save(path, runtime, opt, step, coverage):
        safe_storage.storage_check(300_000_000)
        write(out / 'teacher_training_cost.json', runtime.teacher.cost())
        return original_save(path, runtime, opt, step, coverage)

    def load(path, runtime, opt=None):
        state = original_load(path, runtime, opt)
        assert opt is not None and state['step'] == target
        assert state['initialization']['v60_arm'] == args.arm
        return state

    def protocol_write(path, value):
        if path.name == 'protocol.json':
            value['validation_indices'] = identity['validation_indices']
            value.update(v60_plan_sha256=identity['identity_sha256'], arm=args.arm,
                         head_lr=1e-5, video_or_method_lr=1e-5, batch_size=1, accumulation=1,
                         attention_weight=identity['attention_weight'], point_weight=.1,
                         main_training_not_admitted=True, new_teacher_targets_stored_on_disk=False,
                         teacher_RAM_max_entries=64, training='clean LIBERO10 only', independent_C0=True,
                         real_action_query_offset=2, state_prefix=1, native_query_index=3,
                         teacher_target_in_actor_input=False, new_action_queries=0)
        original_write(path, value)

    def validate(runtime, data, indices):
        return actual_validate(runtime, data, identity['validation_indices'] if data.split == 'validation' else indices)

    core.Runtime, core.update, core.validate = factory, checked_update, validate
    core.save, core.load, core.write = save, load, protocol_write
    core.run(Namespace(label=out.parents[1].name, seed=0, updates=target, resume=None,
                       small_fit=args.stage == 'smallfit512', weight=.1), 'warm_theia')
    physical = (out / 'latest.pt').resolve()
    locked = physical.with_name(f'step_{target:05d}_locked.pt')
    assert not locked.exists()
    os.link(physical, locked)
    link_checkpoint(out / locked.name, locked)
    write(out / 'locked_endpoint.json', dict(status='completed', step=target,
          checkpoint=str(locked), sha256=sha(locked)))


if __name__ == '__main__':
    main()
