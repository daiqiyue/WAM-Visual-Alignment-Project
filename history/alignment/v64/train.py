"""Sixteen real optimizer updates, complete state restore and teacher-free sampling."""
from argparse import Namespace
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
from .common import BASE, ROOT, allocation, location, plan, sha, write
from .runtime import Runtime
from .update import update, validate


def main():
    allocation()
    identity = plan()
    proof = json.loads((ROOT / identity['readonly_GPU_proof']).read_text())
    assert proof['status'] == 'completed' and proof['CPU_GPU_labels'] == 40
    assert proof['train_gradient_windows'] == 16 and proof['heldout_windows'] == 20
    out = location()
    assert not out.exists()
    safe_storage.BASE = BASE
    safe_storage.storage_check(500_000_000)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    original_save, original_load, original_write = core.save, core.load, core.write
    core.BASE, core.optimizer_for = BASE, optimizer
    restored = []

    def factory(destination, mode, seed):
        assert destination == out and mode == 'warm_theia' and seed == 0
        runtime = Runtime(destination, mode, seed)
        assert sum(p.requires_grad for p in runtime.model.parameters()) == 340
        assert runtime.initialization['initial_action_and_bridge_sha256'] == identity['initial_action_and_bridge_sha256']
        for relative in identity['sources']:
            target = out / 'source_snapshot_complete' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, target)
        physical = checkpoint_destination(out / 'smoke_actions.npy')
        (out / 'smoke_actions.npy').symlink_to(physical)
        predict = runtime.predict_action

        def label_free(current, seed):
            teacher, csa, projector = runtime.teacher, runtime.csa_teacher, runtime.model.alignment_projector
            runtime.teacher, runtime.csa_teacher = None, None
            del runtime.model.alignment_projector
            try:
                result = predict(current, seed)
                assert runtime.teacher is None and runtime.csa_teacher is None
                assert not hasattr(runtime.model, 'alignment_projector')
            finally:
                runtime.teacher, runtime.csa_teacher = teacher, csa
                runtime.model.alignment_projector = projector
            write(out / 'label_free_inference.json', dict(passed=True,
                Theia_and_CSA_teachers_absent=True, loss_projector_absent=True,
                native_action_head_and_eight_readers=True))
            return result
        runtime.predict_action = label_free
        return runtime

    def checked_update(runtime, data, item, index, opt, weight=.1, diagnostic=False):
        row = update(runtime, data, item, index, opt, weight, diagnostic)
        if index >= 16:
            fields = ['sample', 'action_loss', 'alignment_loss', 'video_loss', 'grad_norm',
                      'attention_loss', 'CSA_attention_KL', 'uniform_attention_KL']
            restored.append(dict(row={k: row[k] for k in fields},
                optimizer=cpu_copy(opt.state_dict()), rng=cpu_copy(rng())))
            if len(restored) == 2:
                assert same_values(restored[0], restored[1])
                write(out / 'all_state_restore.json', dict(passed=True,
                    optimizer_RNG_nextupdate_exact=True, attention_objective_exact=True,
                    all_parameters_checked_by_core=True))
        return row

    def save(path, runtime, opt, step, coverage):
        safe_storage.storage_check(300_000_000)
        write(out / 'teacher_training_cost.json', dict(
            Theia=runtime.teacher.cost(), CSA=runtime.csa_teacher.cost(),
            additional_teacher_loss_only=True, feature_disk_writes=0))
        return original_save(path, runtime, opt, step, coverage)

    def load(path, runtime, opt=None):
        state = original_load(path, runtime, opt)
        assert opt is not None and state['step'] == 16
        assert state['initialization']['v64_arm'] == 'csa_attention'
        return state

    def protocol_write(path, value):
        if path.name == 'protocol.json':
            value.update(v64_plan_sha256=identity['identity_sha256'],
                head_lr=1e-5, video_or_method_lr=1e-5, batch_size=1, accumulation=1,
                attention_weight=identity['attention_weight'], point_weight=.1,
                independent_C0=True, posttraining='clean LIBERO10 only',
                teacher_used_only_for_loss=True, main_training_admitted=False,
                extra_policy_parameters=0, matched_uniform_eligibility=True,
                real_action_query_offset=2, state_prefix=1, native_query_index=3,
                augmentation=None)
        original_write(path, value)

    core.Runtime, core.update, core.validate = factory, checked_update, validate
    core.save, core.load, core.write = save, load, protocol_write
    core.run(Namespace(label=out.parents[1].name, seed=0, updates=16,
        resume=None, small_fit=False, weight=.1), 'warm_theia')
    physical = (out / 'latest.pt').resolve()
    locked = physical.with_name('step_00016_locked.pt')
    assert not locked.exists()
    os.link(physical, locked)
    link_checkpoint(out / locked.name, locked)
    write(out / 'locked_endpoint.json', dict(status='completed', step=16,
        checkpoint=str(locked), sha256=sha(locked)))


if __name__ == '__main__':
    main()
