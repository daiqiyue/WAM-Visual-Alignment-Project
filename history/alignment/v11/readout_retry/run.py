"""Split the actual training projector metric by time/view at fixed checkpoints."""
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
from types import MethodType, SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from v6.checkpoint import load
from v6.data import Windows
from v6.teachers import PatchTeacher
from v8.augmentation import augment_current
from v11.runtime import Runtime

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())


def forbidden_encode(*args, **kwargs):
    raise AssertionError('All fixed target features must already be cached; no encoder forward allowed')


@torch.no_grad()
def run(config):
    assert torch.cuda.device_count() == 1 and 'H100' in torch.cuda.get_device_name()
    torch.set_num_threads(8); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
    output = BASE / 'readout_retry/outputs/fixed0_1000_2000_attempt1'
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / 'status.json'; assert not status_path.exists(), 'Preserve the original attempt and all failures'
    status = dict(status='running', job_id=os.environ['SLURM_JOB_ID'], steps=config['steps'],
        fixed_windows=20, new_rollouts=0, training_updates=0, completed_stages=[])
    status_path.write_text(json.dumps(status, indent=2)+'\n')
    try:
        runtime = Runtime(output, 'teacher_anchored', seed=0, inference=True)
        assert runtime.teacher is None
        queued = read(BASE/'readout_retry/job.json')
        assert queued['job_id'] == os.environ['SLURM_JOB_ID'] and queued['protocol_sha256'] == config['identity_sha256']
        train = Path(config['training_output']); assert runtime.initialization == read(train / 'initialization.json')
        data = Windows('validation')
        cache = ROOT / config['cache']
        teacher = SimpleNamespace(cache=cache, identity=read(cache/'identity.json'), encode=forbidden_encode)
        teacher.targets = MethodType(PatchTeacher.targets, teacher)
        rows = []; stage_hashes = {}; maps = []
        for step in config['steps']:
            if step:
                checkpoint = train / f'step_{step:05d}_locked.pt'
                expected_sha = config['checkpoint1000_sha256'] if step == 1000 else queued['checkpoint2000_sha256']
                assert sha(checkpoint) == expected_sha
                payload = load(checkpoint, runtime); assert payload['step'] == step; del payload
                stage_hashes[str(step)] = sha(checkpoint)
            else: stage_hashes['0'] = 'fresh_original_C0_and_seed0_projector_no_trained_parameters'
            runtime.model.eval()
            expected = read(train / f'validation_{step:05d}.json')
            assert [r['sample'] for r in expected['samples']] == [r['sample'] for r in config['cases']]
            stage_maps = []
            for i, case in enumerate(config['cases']):
                validation_index = case['validation_index']
                item = data.get(validation_index); assert item['key'] == case['sample'] and item['task_index'] == case['task_index']
                target = teacher.targets(item, data)
                augmented, _ = augment_current(item['current'], 1900000+validation_index)
                branch_maps = []
                for name, current in [('clean', item['current']), ('augmented', augmented)]:
                    features, mapping = runtime.action_conditioning_pass(current, 900+validation_index)
                    assert mapping['rgb_indices'] == [0, 2, 4, 6, 8] and mapping['camera_order'] == ['external', 'wrist']
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        projected = runtime.model.alignment_projector(features[17])
                    distances = 1-F.cosine_similarity(projected.float(), target.float(), dim=-1)
                    mask = distances.new_tensor([1., float(item['future_valid'][0])]).repeat_interleave(392)[None]
                    aggregate = float((distances*mask).sum()/mask.sum())
                    key = 'clean_alignment_loss' if name == 'clean' else 'alignment_loss'
                    recorded = expected['samples'][i][key]
                    assert abs(aggregate-recorded) <= 2e-6, ('Original validation not reproduced', step, i, name, aggregate, recorded)
                    grid = distances.reshape(2, 14, 28).float()
                    camera_maps = torch.stack([grid[:, :, :14], grid[:, :, 14:]], dim=1).cpu().numpy()
                    branch_maps.append(camera_maps)
                    for time in range(2):
                        valid = time == 0 or bool(item['future_valid'][0])
                        for view, camera in enumerate(['external', 'wrist']):
                            rows.append(dict(step=step, sample=case['sample'], task_index=case['task_index'], branch=name,
                                validation_index=validation_index, video_seed=900+validation_index, augmentation_seed=1900000+validation_index,
                                temporal_group='current_T0' if time == 0 else 'future_group_first_RGB_offset2', view=camera,
                                valid=valid, cosine_loss=float(camera_maps[time, view].mean()) if valid else None,
                                original_aggregate=aggregate, original_recorded_aggregate=recorded,
                                absolute_reproduction_error=abs(aggregate-recorded)))
                    del features, projected, distances
                stage_maps.append(np.stack(branch_maps))
            maps.append(np.stack(stage_maps)); runtime.reference_cache.clear()
            status['completed_stages'].append(step)
            status_path.write_text(json.dumps(status, indent=2)+'\n')
            print(json.dumps(dict(completed_checkpoint=step, windows=20, branches=2, original_aggregate_reproduced=True)), flush=True)
        assert len(rows) == 3*20*2*2*2
        with (output / 'per_window_time_view.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        arrays = np.stack(maps).astype(np.float32)
        assert arrays.shape == (3, 20, 2, 2, 2, 14, 14) and np.isfinite(arrays).all()
        storage = read(ROOT/'alignment/v6/storage.json')
        assets = Path(storage['assets_root'])/'analysis_exports/alignment/v11/readout'
        assets.mkdir(parents=True, exist_ok=True); physical = assets/'fixed0_1000_2000_retry1_loss_maps.npy'
        assert not physical.exists(); np.save(physical, arrays); (output/'loss_maps.npy').symlink_to(physical)
        summary = []
        for step in config['steps']:
            for branch in ['clean', 'augmented']:
                for temporal in ['current_T0', 'future_group_first_RGB_offset2']:
                    for view in ['external', 'wrist']:
                        selected = [r['cosine_loss'] for r in rows if r['step']==step and r['branch']==branch and r['temporal_group']==temporal and r['view']==view and r['valid']]
                        summary.append(dict(step=step, branch=branch, temporal_group=temporal, view=view,
                            valid_windows=len(selected), mean_cosine_loss=float(np.mean(selected)) if selected else None))
        result = dict(status='completed_fixed_checkpoint_time_view_readout', job_id=os.environ['SLURM_JOB_ID'],
            checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), protocol_sha256=config['identity_sha256'],
            checkpoint_sha256=stage_hashes, summary=summary, records=len(rows),
            original_aggregate_max_absolute_error=max(r['absolute_reproduction_error'] for r in rows),
            new_rollouts=0, training_updates=0, teacher_encoder_loaded=False, new_teacher_features_generated=0,
            loss_map_shape=list(arrays.shape), loss_map_axes=['checkpoint','window','clean_augmented','current_future','external_wrist','row','col'],
            peak_allocated_bytes=torch.cuda.max_memory_allocated())
        (output/'readout.json').write_text(json.dumps(result, indent=2)+'\n')
        lines = ['# Fixed Theia projector readout by time and view', '',
            'Original C0/1000/2000; same20 validation windows/10 posttraining-disjoint episodes, both clean and exact existing augmented observations. No training or simulator rollout, no teacher encoder forward. All original per-window aggregate validation metrics reproduced before splitting.', '',
            '|Step|Branch|Time|View|Windows|1-cosine|', '|---:|---|---|---|---:|---:|']
        for row in summary:
            metric = 'unavailable' if row['mean_cosine_loss'] is None else f"{row['mean_cosine_loss']:.8f}"
            lines.append(f"|{row['step']}|{row['branch']}|{row['temporal_group']}|{row['view']}|{row['valid_windows']}|{metric}|")
        lines += ['', 'The future latent group represents RGB offsets2/4/6/8; the existing auxiliary target is first representative offset2 only. Views split native token columns0:14/14:28. H17 is the zero-based post-block action-memory source. No time/position/action protocol changed.',
            'This probes the train-only projector on the actual video-feature source. It is not a success-rate measurement, intervention or evidence that future supervision causes OOD gains. Projector is retained for this auxiliary readout only; policy rollout inference drops it. All raw per-patch losses are small scalar maps, not a dataset hidden-state cache.']
        (output/'readout.md').write_text('\n'.join(lines)+'\n')
        status.update(status='completed', records=len(rows), original_aggregates_reproduced=True)
    except Exception:
        import traceback
        status.update(status='failed', error=traceback.format_exc()); raise
    finally: status_path.write_text(json.dumps(status, indent=2)+'\n')
