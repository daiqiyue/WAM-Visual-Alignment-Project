"""Existing same-state RGB pairs only; no policies, rendering, or training."""
import csv
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from v33.common import ROOT, SHARED, allocation, digest, now, sha, write
from v34 import safe_storage

BASE = ROOT / 'alignment/v43'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v43_teacher_sensitivity'


def plan():
    value = json.loads((BASE / 'plan.json').read_text())
    assert value['identity_sha256'] == digest({k: v for k, v in value.items() if k != 'identity_sha256'})
    for name, expected in value['sources'].items():
        assert sha(ROOT / name) == expected, name
    return value


def cosine(a, b):
    return float(F.cosine_similarity(a.float(), b.float(), dim=-1, eps=1e-8).mean())


def main():
    allocation(); identity = plan(); safe_storage.BASE = BASE
    safe_storage.storage_check(1_000_000_000)
    assert not (BASE / 'result.json').exists()
    ASSETS.mkdir(parents=True, exist_ok=True)
    (ASSETS / 'cache').mkdir(exist_ok=True)
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(43); torch.cuda.manual_seed_all(43)
    import v6.teachers as source
    # Existing weights/processors are aliased; all new outputs/cache are isolated.
    source.BASE = BASE
    teacher = source.PatchTeacher('theia')
    assert teacher.cache.resolve().is_relative_to(ASSETS)
    assert teacher.identity['revision'] == identity['teacher_revision']
    assert not teacher.model.training and not any(p.requires_grad for p in teacher.model.parameters())

    def forbidden(*args, **kwargs):
        raise AssertionError('Training target cache/teacher interface is forbidden in this OOD-only diagnostic')
    teacher.targets = forbidden
    output = ASSETS / 'probe'; output.mkdir(exist_ok=False)
    (BASE / 'probe_results').symlink_to(output, target_is_directory=True)
    features = output / 'features'; features.mkdir()
    status = dict(status='running', job=os.environ['SLURM_JOB_ID'], plan_sha256=identity['identity_sha256'],
        completed_pairs=0, no_policy_loaded=True, new_training_updates=0, new_rollouts=0)
    write(BASE / 'status.json', status)
    encoded = {}; extraction_seconds = 0.; rows = []; started = time.monotonic()

    def encode(rgb):
        nonlocal extraction_seconds
        import hashlib
        key = hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
        if key not in encoded:
            before = time.perf_counter()
            value = teacher.encode([rgb])[0].detach().cpu().to(torch.bfloat16).reshape(196, 768)
            torch.cuda.synchronize(); extraction_seconds += time.perf_counter() - before
            assert value.shape == (196, 768) and torch.isfinite(value).all()
            torch.save(dict(feature=value, RGB_sha256=key, teacher_identity=teacher.identity,
                role='evaluation only, never a training target cache'), features / (key + '.pt'))
            encoded[key] = value.float()
        return encoded[key]

    for item in identity['pairs']:
        path = ROOT / item['npz']; assert sha(path) == item['sha256']
        with np.load(path, allow_pickle=False) as arrays:
            for first, second in [('clean_states', 'perturbed_states'), ('proprio', 'perturbed_proprio'),
                                  ('camera_geometry', 'perturbed_camera_geometry')]:
                assert np.array_equal(arrays[first], arrays[second]), (item['pair_id'], first)
            clean_rgb, changed_rgb = arrays['clean_rgb'], arrays['perturbed_rgb']
            assert clean_rgb.shape == changed_rgb.shape == (5, 2, 256, 256, 3)
            assert clean_rgb.dtype == changed_rgb.dtype == np.uint8
            clean = [[encode(clean_rgb[t, v]) for v in range(2)] for t in range(5)]
            changed = [[encode(changed_rgb[t, v]) for v in range(2)] for t in range(5)]
            for t, offset in enumerate([0, 2, 4, 6, 8]):
                for view, camera in enumerate(['external', 'wrist']):
                    a, b = clean[t][view], changed[t][view]
                    difference = (b - a).norm()
                    gram_a = F.normalize(a, dim=-1) @ F.normalize(a, dim=-1).T
                    gram_b = F.normalize(b, dim=-1) @ F.normalize(b, dim=-1).T
                    row = dict(pair_id=item['pair_id'], task_index=item['task_index'], category=item['category'],
                        RGB_offset=offset, camera=camera, patch_cosine=cosine(a, b),
                        pooled_feature_cosine=cosine(a.mean(0)[None], b.mean(0)[None]),
                        absolute_feature_relative_L2=float(difference / a.norm().clamp_min(1e-8)),
                        relation_Gram_MSE=float((gram_b - gram_a).square().mean()),
                        RGB_RMSE_0to1=float(np.sqrt(np.mean(((changed_rgb[t,view].astype(np.float32)-clean_rgb[t,view])/255.)**2))))
                    if t:
                        da, db = a - clean[0][view], b - changed[0][view]
                        norm = da.norm(); row['clean_temporal_change_norm'] = float(norm)
                        row['delta_metrics_available'] = bool(norm > 1e-8)
                        if norm > 1e-8:
                            active = da.norm(dim=-1).topk(20).indices
                            active = active[da[active].norm(dim=-1) > 1e-8]
                            error = (db - da).norm()
                            row.update(delta_cosine_all_patches=cosine(da, db),
                                delta_cosine_clean_top20=cosine(da[active], db[active]),
                                clean_top20_nonzero_patches=len(active),
                                delta_error_over_clean_change=float(error / norm),
                                absolute_error_over_same_clean_change=float(difference / norm),
                                delta_to_absolute_error_ratio=float(error / difference) if difference > 1e-8 else None)
                    rows.append(row)
        status['completed_pairs'] += 1; write(BASE / 'status.json', status)
    assert len(rows) == 300 and status['completed_pairs'] == 30
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output / 'measurements.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader(); writer.writerows(rows)
    value = dict(status='completed', utc=now(), job=os.environ['SLURM_JOB_ID'], plan_sha256=identity['identity_sha256'],
        teacher_identity=teacher.identity, paired_sources=30, independent_tasks=10,
        measured_view_time_rows=300, RGB_encodings_requested=600, unique_RGB_encodings=len(encoded),
        teacher_extraction_seconds=extraction_seconds, total_program_seconds=time.monotonic()-started,
        measurements=str(output / 'measurements.csv'), measurements_sha256=sha(output / 'measurements.csv'),
        online_policy_teacher_cost='not measured, no policy loaded', new_training_updates=0, new_rollouts=0,
        all_new_features_stored_outside_training_cache=True, original_same_state_inputs_unchanged=True,
        peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
        interpretation='Feature sensitivity is not semantic accuracy or control benefit. Time/view rows are correlated within10 tasks. Absolute and delta cosine have different targets and cannot be ranked as equivalent losses.')
    plan(); write(BASE / 'result.json', value); status.update(status='completed', utc=now()); write(BASE / 'status.json', status)


if __name__ == '__main__':
    try:
        with torch.no_grad():
            main()
    except Exception:
        import traceback
        path = BASE / 'status.json'
        status = json.loads(path.read_text()) if path.exists() else {}
        status.update(status='failed', utc=now(), error=traceback.format_exc(), new_training_updates=0, new_rollouts=0)
        write(path, status)
        raise
