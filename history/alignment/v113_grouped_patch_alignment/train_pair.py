"""Full-size clean-only training for the grouped-patch method and matched control."""
import copy
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import torch

from v6.data import Windows
from v33.common import ROOT, SHARED, allocation, digest, now, sha, write
from v34 import safe_storage
from v34.evaluation_claim import claim
from v34.verify_training import same_values
from v92_checkpoint_io.checkpoint import load, save
from v94_parallel_predictive_evaluation.atomic_scan_recovery.scan import used_bytes
from v107_action_key_main import common as native_training
from v110_key_selected_evaluation import common as native_eval
from v111_scratch_multilayer_head.common import plan as reference_plan, storage_snapshot_lock
from v111_scratch_multilayer_head.runtime import Runtime
from v112_fresh_head_evaluation import common as fresh_eval

from .cohort import ARMS, cache_identity, cache_rows, calibrate, update_pair, validation_pair
from .model import GroupedPatchActionHead
from .teacher import FrozenPatchTeacher

BASE = Path(__file__).resolve().parent
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v113_grouped_patch_alignment'
RESERVATION = 210_000_000


def completed_rollout_suite(directory):
    return (directory / 'full_completed.json').is_file()


def reserve_capacity():
    with storage_snapshot_lock():
        used = used_bytes(ASSETS)
        if (native_training.BASE / 'completed.json').is_file():
            pending_native = 0 if completed_rollout_suite(native_eval.BASE) else max(
                0, 1_800_000_000 - used_bytes(native_eval.ASSETS))
        else:
            native_plan = json.loads((native_training.BASE / 'plan.json').read_text())
            pending_native = max(0, native_plan['all_new_reservation_bytes'] - used_bytes(native_training.ASSETS))
        pending_fresh = 0 if completed_rollout_suite(fresh_eval.BASE) else max(
            0, 650_000_000 - used_bytes(fresh_eval.ASSETS))
        safe_storage.BASE = BASE
        return safe_storage.storage_check(max(0, RESERVATION - used) + pending_native + pending_fresh)


def configuration(reference):
    relative = ('model.py', 'teacher.py', 'matched_update.py', 'cohort.py', 'train_pair.py', 'PAIR_GPU.sbatch')
    smoke = BASE / 'GPU_7185146/completed.json'
    outcome = json.loads(smoke.read_text())
    assert outcome['status'] == 'passed_full_C0_grouped_patch_alignment_GPU_smoke'
    for name in ('model.py', 'teacher.py', 'matched_update.py'):
        assert sha(BASE / name) == outcome['sources'][name]
    sources = dict(reference['sources'])
    for name in relative:
        path = BASE / name
        sources[str(path.relative_to(ROOT))] = sha(path)
    p = dict(role='matched exploratory grouped H17 alignment', sources=sources,
             updates=5000, validate_steps=[0, 1000, 2500, 5000], batch_windows=32,
             repeats=4, learning_rate=0.0001, calibration_windows_per_task=2,
             desired_adapter_gradient_ratio=.1, checkpoint='fixed final5000 in both arms',
             data=reference['cache_manifests']['5000'], independent_val_indices=reference['validation_indices'],
             smoke_sha256=sha(smoke), retain_optimizer=True)
    p['identity_sha256'] = digest(p)
    return p


def save_model(path, model, optimizer, config, initialization, step, coverage):
    # FP32 parameter plus two AdamW moments for each trainable scalar.
    assert 12 * sum(param.numel() for param in model.parameters()) + 2_000_000 <= 100_000_000
    state = SimpleNamespace(model=model, initialization=initialization)
    receipt = save(path, state, optimizer, step, coverage, config, include_optimizer=True)
    assert receipt['bytes'] <= 100_000_000
    expected = copy.deepcopy(model.state_dict())
    with torch.no_grad():
        next(model.parameters()).add_(0.01)
    load(receipt, state, config, optimizer)
    assert same_values(expected, model.state_dict())
    return receipt


def main():
    allocation()
    native_training.assert_training_allowed()
    assert torch.cuda.is_available()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    reference = reference_plan()
    config = configuration(reference)
    job = os.environ['SLURM_JOB_ID']
    started = time.monotonic()
    with claim(BASE, 'paired_fit', 0):
        assert not (BASE / 'training_completed.json').exists()
        write(BASE / f'capacity_before_GPU_{job}.json', reserve_capacity())
        out = BASE / f'PAIR_{job}'
        out.mkdir()
        write(out / 'configuration.json', config)
        rt = Runtime(out / 'runtime', reference)
        train, val = Windows('train'), Windows('validation')
        manifest_path = Path(config['data']['path'])
        assert sha(manifest_path) == config['data']['sha256']
        manifest = json.loads(manifest_path.read_text())['rows']
        for row in manifest:
            spec = train.spec(row['index'])
            assert all(row[key] == spec[key] for key in ('split', 'episode_index', 'frame', 'task_index'))
        teacher = FrozenPatchTeacher('cuda')
        progress = lambda split, count: print('CACHE', split, count, flush=True)
        training = cache_rows(rt, teacher, train, [row['index'] for row in manifest], progress=progress)
        validation = cache_rows(rt, teacher, val, config['independent_val_indices'], progress=progress)
        del teacher
        training_eps = {row['episode_index'] for row in training}
        validation_eps = {row['episode_index'] for row in validation}
        assert len(training) == 5000 and len(training_eps) == 308
        assert len(validation) == 142 and len(validation_eps) == 71
        assert training_eps.isdisjoint(validation_eps)
        cache = dict(train_sha256=cache_identity(training), val_sha256=cache_identity(validation),
                     train_windows=5000, val_windows=142, teacher_cache_in_RAM=True)
        write(out / 'cache.json', cache)

        start = GroupedPatchActionHead(reference['width'], seed=reference['head_seed']).cuda()
        assert same_values(start.action_head.state_dict(), rt.model.state_dict())
        models = {'control': start, 'grouped_patch': copy.deepcopy(start)}
        assert same_values(models['control'].state_dict(), models['grouped_patch'].state_dict())
        optimizers = {arm: torch.optim.AdamW(model.parameters(), lr=config['learning_rate'],
                                             betas=(.9, .95), weight_decay=1e-8)
                      for arm, model in models.items()}
        calibration = calibrate(models['grouped_patch'], training,
                                per_task=config['calibration_windows_per_task'],
                                desired_gradient_ratio=config['desired_adapter_gradient_ratio'])
        write(out / 'gradient_calibration.json', calibration)
        seen = set()
        for step in range(config['updates'] + 1):
            if step:
                row = update_pair(models, optimizers, training, step - 1,
                                  batch_windows=config['batch_windows'], repeats=config['repeats'],
                                  alignment_weight=calibration['weight'])
                if step == 1:
                    assert row['control']['action_FM'] == row['grouped_patch']['action_FM']
                seen.update(row['cache_indices'])
                with (out / 'updates.jsonl').open('a') as stream:
                    stream.write(json.dumps(row) + '\n')
                if step % 100 == 0:
                    print('MATCHED_TRAIN', step, flush=True)
            if step in config['validate_steps']:
                write(out / f'validation_{step:05d}.json', validation_pair(models, validation, config['repeats']))
        assert seen == set(range(5000))
        assert all(param.grad is None for param in rt.encoder.model.parameters())
        coverage = dict(clean_train_episodes=len(training_eps), clean_train_windows=len(seen),
                        update_count_per_arm=config['updates'], seen_indices=sorted(seen))
        write(out / 'capacity_before_save.json', reserve_capacity())
        receipts = {}
        for arm in ARMS:
            initial = dict(rt.initialization, version='v113_grouped_H17_policy_v1',
                           experiment=config['identity_sha256'], arm=arm, alignment=arm == 'grouped_patch',
                           cache=cache, alignment_weight=calibration['weight'] if arm == 'grouped_patch' else 0)
            receipts[arm] = save_model(ASSETS / f'GPU_{job}' / f'{arm}_final5000.pt.gz',
                                       models[arm], optimizers[arm], config, initial, config['updates'], coverage)
        result = dict(status='completed_matched_grouped_patch_GPU_training', utc=now(), GPU_job=job,
                      configuration_sha256=sha(out / 'configuration.json'), cache=cache,
                      model_receipts=receipts, coverage=coverage, elapsed_seconds=time.monotonic()-started,
                      clean_rollouts=0, OOD_rollouts=0)
        write(out / 'completed.json', result)
        write(BASE / 'training_completed.json', result)


if __name__ == '__main__':
    main()
