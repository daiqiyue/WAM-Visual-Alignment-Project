"""Duration-only continuation of the same four-window qualification; no fullrun admission."""
from pathlib import Path
import json
import os
import random
import shutil
import traceback
import numpy as np
import torch
from v6.checkpoint import save, load, rng
from v6.data import Windows
from v6.storage import checkpoint_destination, link_checkpoint
from v7.train import optimizer
from v34 import safe_storage
from v34.verify_training import same_values
from v36.qualify_training import cpu_copy
from v44.common import BASE, ROOT, allocation, digest, now, sha, write
from v44.runtime import Runtime
from v44.train_restore_v2 import update, validate
OUT = BASE / 'outputs/delta_smallfit4096_duration2/warm_theia/seed0'

def identity():
    value = json.loads((BASE / 'diagnostics/fit4096_execution_plan.json').read_text())
    assert value['identity_sha256'] == digest({k: v for (k, v) in value.items() if k != 'identity_sha256'})
    for (name, expected) in value['sources'].items():
        assert sha(ROOT / name) == expected, name
    return value

def main():
    allocation()
    plan = identity()
    decision = json.loads((BASE / 'fit4096_admission.json').read_text())
    assert decision['status'] == 'admitted_duration_only' and decision['execution_plan_sha256'] == plan['identity_sha256']
    origin = Path(decision['checkpoint'])
    assert sha(origin) == decision['checkpoint_sha256']
    assert not OUT.exists()
    OUT.mkdir(parents=True)
    status = dict(status='running', job=os.environ['SLURM_JOB_ID'], start=2048, target=4096, updates_completed=2048, scope='same four cleantrainwindows, durationonly qualification; not maintraining', execution_plan_sha256=plan['identity_sha256'])
    write(OUT / 'status.json', status)
    try:
        safe_storage.BASE = BASE
        safe_storage.storage_check(1000000000)
        torch.set_num_threads(8)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        runtime = Runtime(OUT, 'warm_theia', 0, arm='delta')
        runtime.delta_weight = json.loads((BASE / 'calibration.json').read_text())['coefficient']
        opt = optimizer(runtime)
        state = load(origin, runtime, opt)
        assert state['step'] == 2048
        assert all((g['lr'] == 1e-05 for g in opt.param_groups))
        for (name, param) in runtime.model.named_parameters():
            if param.requires_grad:
                assert torch.equal(param.detach().cpu(), state['parameters'][name]), name
        assert same_values(cpu_copy(opt.state_dict()), cpu_copy(state['optimizer']))
        assert same_values(rng(), state['rng'])
        parameter_names = set(state['parameters'])
        (train, validation) = (Windows('train'), Windows('validation'))
        train.coverage = set(state['coverage']['windows'])
        train.episodes_used = set(state['coverage']['episodes'])
        assert len(train.coverage) == 4 and len(train.episodes_used) == 4
        old = origin.parent
        protocol = json.loads((old / 'protocol.json').read_text())
        val_indices = protocol['validation_indices']
        assert len(val_indices) == 20
        write(OUT / 'protocol.json', dict(scope='qualification duration extension only', start=2048, target=4096, new_updates=2048, execution_plan_sha256=plan['identity_sha256'], origin=str(origin), origin_sha256=decision['checkpoint_sha256'], same_calibrated_coefficient=runtime.delta_weight, small_fit_train_specs=protocol['small_fit_train_specs'], validation_indices=val_indices, optimizer_LR=1e-05, batch_size=1, accumulation=1, teacher_future_loss_only=True, main_training_not_admitted=True, no_OOD_or_aug_training=True))
        for name in plan['extension_sources']:
            path = OUT / 'source_snapshot_extension' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, path)
        del state

        def measure(step):
            v = validate(runtime, validation, val_indices)
            t = validate(runtime, train, list(range(4)))
            runtime.reference_cache.clear()
            for (kind, value) in [('validation', v), ('train_probe', t)]:
                if step == 2048:
                    assert same_values(value, json.loads((old / f'{kind}_02048.json').read_text())), kind
                write(OUT / f'{kind}_{step:05d}.json', value)
            return dict(step=step, train={k: x for (k, x) in t.items() if k != 'samples'}, validation={k: x for (k, x) in v.items() if k != 'samples'})
        points = [measure(2048)]
        write(OUT / 'resume_exact.json', dict(passed=True, all_parameters_optimizer_RNG_exact=True, both_source_probes_exact=True))
        for index in range(2048, 4096):
            row = update(runtime, train, train.get(index % 4), index, opt, 0.1, diagnostic=index == 2048)
            with (OUT / 'updates.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            status['updates_completed'] = index + 1
            if (index + 1) % 10 == 0:
                write(OUT / 'status.json', status)
                print(json.dumps({k: v for (k, v) in row.items() if k != 'diagnostics'}), flush=True)
            if index + 1 in [3072, 4096]:
                points.append(measure(index + 1))
                safe_storage.storage_check(1000000000)
                save(OUT / 'latest.pt', runtime, opt, index + 1, train.coverage_report())
                if index + 1 == 3072:
                    physical = (OUT / 'latest.pt').resolve()
                    locked = physical.with_name('step_03072_locked.pt')
                    assert not locked.exists()
                    os.link(physical, locked)
                    link_checkpoint(OUT / 'step_03072_locked.pt', locked)
        item = train.get(4096 % 4)
        expected = update(runtime, train, item, 4096, opt, 0.1)
        parameters = {name: p.detach().cpu().clone() for (name, p) in runtime.model.named_parameters() if p.requires_grad}
        expected_state = dict(optimizer=cpu_copy(opt.state_dict()), rng=cpu_copy(rng()))
        load(OUT / 'latest.pt', runtime, opt)
        actual = update(runtime, train, item, 4096, opt, 0.1)
        assert set(parameters) == parameter_names
        assert all((torch.equal(p.detach().cpu(), parameters[name]) for (name, p) in runtime.model.named_parameters() if p.requires_grad))
        assert same_values(expected_state, dict(optimizer=cpu_copy(opt.state_dict()), rng=cpu_copy(rng())))
        for field in ['sample', 'action_loss', 'alignment_loss', 'delta_loss', 'video_loss', 'grad_norm']:
            assert expected[field] == actual[field], field
        load(OUT / 'latest.pt', runtime, opt)
        write(OUT / 'all_state_restore.json', dict(passed=True, all_parameters_optimizer_RNG_nextupdate_exact=True, trainable_tensors=len(parameter_names), target=4096))
        original_teacher = runtime.teacher.targets

        def forbidden(*_a, **_k):
            raise AssertionError('Teacherlabel requested during native execution')
        runtime.teacher.targets = forbidden
        try:
            a = runtime.predict_action(item['current'], 81)
            b = runtime.predict_action(item['current'], 81)
        finally:
            runtime.teacher.targets = original_teacher
        assert a.shape == (8, 7) and np.isfinite(a).all() and np.array_equal(a, b)
        assert runtime.model.action_model.routing_trace == list(range(8)) * 4
        action_path = checkpoint_destination(OUT / 'smoke_actions.npy')
        np.save(action_path, a)
        link_checkpoint(OUT / 'smoke_actions.npy', action_path)
        physical = (OUT / 'latest.pt').resolve()
        locked = physical.with_name('step_04096_locked.pt')
        assert not locked.exists()
        os.link(physical, locked)
        link_checkpoint(OUT / 'step_04096_locked.pt', locked)
        write(OUT / 'locked_endpoint.json', dict(status='completed', target=4096, path=str(locked), sha256=sha(locked), checkpoint_bytes=locked.stat().st_size))
        status.update(status='completed', updates_completed=4096, new_updates=2048, points=points, native_teacher_free_repeat=True, restore_passed=True, checkpoint=str(locked), checkpoint_sha256=sha(locked), main_training_not_yet_admitted=True)
    except Exception:
        status.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        write(OUT / 'status.json', status)
if __name__ == '__main__':
    main()
