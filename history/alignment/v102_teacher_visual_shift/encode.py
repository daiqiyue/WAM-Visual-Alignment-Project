"""Encode saved observations only; never instantiate or update a policy."""
import os
import time
import numpy as np
import torch
from v33.common import allocation, now, write, sha
from v67_arps.teacher import Teacher
from v66_arps.teacher_fields import pool_video_tokens
from v6.checkpoint import rng
from v34.verify_training import same_values
from .common import BASE, ASSETS, plan


def main():
    resources = allocation()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = plan()
    assert not ASSETS.exists()
    ASSETS.mkdir(parents=True)
    for item in p['teacher_files']:
        assert sha(item['path']) == item['sha256']
    torch.manual_seed(102000)
    torch.cuda.manual_seed_all(102000)
    before = rng()
    teacher = Teacher()
    assert same_values(before, rng())
    assert all(not q.requires_grad for q in teacher.model.parameters())
    rows = []
    encoding_seconds = 0.
    started = time.perf_counter()
    for i, case in enumerate(p['cases']):
        assert sha(case['input_npz']) == case['input_sha256']
        with np.load(case['input_npz'], allow_pickle=False) as source:
            clips = [np.repeat(source[name][None], 4, axis=0) for name in ['image', 'wrist_image']]
        before = rng()
        pixels = teacher.processor(videos=clips, return_tensors='pt')['pixel_values_videos'].float().cuda()
        assert tuple(pixels.shape) == (2, 4, 3, 256, 256)
        torch.cuda.synchronize()
        tick = time.perf_counter()
        features = teacher.encode(pixels)
        assert tuple(features.shape) == (2, 512, 1024) and bool(torch.isfinite(features).all())
        field = pool_video_tokens(features, 4, 16, 8).cpu().numpy()
        torch.cuda.synchronize()
        encoding_seconds += time.perf_counter() - tick
        assert same_values(before, rng())
        assert field.shape == (2, 64, 1024) and field.dtype == np.float32
        rows.append(field)
        if (i + 1) % 20 == 0:
            print('ENCODED_SAVED_INPUTS', i + 1, flush=True)
    raw = np.stack(rows)
    path = ASSETS / 'raw_teacher_fields.npz'
    np.savez_compressed(path, fields=raw)
    assert sum(f.stat().st_size for f in ASSETS.iterdir()) < p['maximum_added_shared_bytes']
    receipt = dict(status='completed_saved140_frozen_teacher_encoding_GPU_pending_CPU', utc=now(),
                   GPU_job=os.environ['SLURM_JOB_ID'], plan_sha256=p['identity_sha256'], resources=resources,
                   fields=str(path), fields_sha256=sha(path), shape=list(raw.shape), dtype=str(raw.dtype),
                   input_windows=140, encoded_camera_clips=280, distinct_demonstrations='not inferred from static repeats',
                   static_frames_per_clip=4, model_encoding_and_pooling_seconds=encoding_seconds,
                   total_after_teacher_load_seconds=time.perf_counter() - started,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(), teacher_all_frozen=True,
                   encoder_preserves_RNG=True, optimizer_updates=0, new_rollouts=0,
                   teacher_stats_unchanged=sha(p['teacher_stats']) == p['teacher_stats_sha256'])
    assert receipt['teacher_stats_unchanged']
    write(ASSETS / 'GPU_completed.json', receipt)
    write(BASE / 'GPU_completed.json', receipt)
    print('FROZEN_TEACHER_ENCODING_COMPLETED', flush=True)


if __name__ == '__main__':
    main()
