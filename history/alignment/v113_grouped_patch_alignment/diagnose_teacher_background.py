"""Read-only diagnostic of the exact grouped-patch teacher on saved dev starts."""
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from v33.common import now, sha, write
from v100_native_relation_evaluation.common import BASE as NATIVE
from v112_fresh_head_evaluation.common import BASE as FRESH

from .teacher import ASSET, FrozenPatchTeacher

BASE = Path(__file__).resolve().parent


@torch.no_grad()
def extract(teacher, root):
    with np.load(root / 'first_current_before_guard.npz', allow_pickle=False) as started:
        rgb = np.stack([started['image'], started['wrist_image']])
    imaging = torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 255
    imaging = F.interpolate(imaging, (448, 448), mode='bilinear', align_corners=False)
    imaging = (imaging - imaging.new_tensor([.485, .456, .406])[None, :, None, None]) / imaging.new_tensor(
        [.229, .224, .225])[None, :, None, None]
    output = teacher.model(pixel_values=imaging).last_hidden_state[:, 1 + teacher.model.config.num_register_tokens:]
    assert output.shape == (2, 1024, 768)
    grid = output.float().reshape(2, 32, 32, 768).permute(0, 3, 1, 2)
    resized = F.interpolate(grid, (14, 14), mode='bilinear', align_corners=False)
    return F.normalize(resized.flatten(start_dim=2).transpose(1, 2), dim=-1)


def measure(left, right):
    raw = (left*right).sum(dim=-1).mean(dim=-1)
    shift = right-left
    centered = shift-shift.mean(dim=1, keepdim=True)
    raw_mse = shift.square().mean(dim=(1, 2)).clamp_min(torch.finfo(shift.dtype).tiny)
    left_rel, right_rel = (x @ x.transpose(1, 2) for x in (left, right))
    return dict(raw_patch_cosine=raw.tolist(), global_shift_fraction=(1-centered.square().mean(dim=(1, 2))/raw_mse).tolist(),
                spatial_relation_RMS=(left_rel-right_rel).square().mean(dim=(1, 2)).sqrt().tolist())


def main():
    assert not torch.cuda.is_available()
    torch.set_num_threads(8)
    proof = FRESH / 'native_background_readback.json'
    diagnostics = json.loads(proof.read_text())
    assert diagnostics['all_40_exact_start_physics'] and len(diagnostics['rows']) == 40
    with (NATIVE / 'full_results/rollouts.csv').open(newline='') as stream:
        baseline = {row['case_id']: row for row in csv.DictReader(stream) if row['arm'] == 'none'}
    observations = {}
    teacher = FrozenPatchTeacher('cpu')
    feature_comparisons = []
    for paired in diagnostics['rows']:
        bg, clean = (baseline[paired[key]] for key in ('case_id', 'clean_case'))
        for row, stamp in [(bg, paired['independent_background_source_sha256']),
                           (clean, paired['independent_clean_source_sha256'])]:
            if row['case_id'] not in observations:
                assert sha(row['metadata']) == stamp
                observations[row['case_id']] = extract(teacher, Path(row['metadata']).parent)
        feature_comparisons.append(dict(case=bg['case_id'], matched_clean=clean['case_id'],
            **measure(observations[clean['case_id']], observations[bg['case_id']])))
        print('FEATURE_PAIR', len(feature_comparisons), flush=True)
    assert len(observations) == 60
    comparison = [measure(observations[f'clean_t{task:02}_i07'], observations[f'clean_t{task:02}_i08']) for task in range(10)]
    metrics = tuple(comparison[0].keys())
    medians = {name: {metric: np.median([row[metric] for row in rows], axis=0).tolist() for metric in metrics}
        for name, rows in [('same_physics_background', feature_comparisons), ('different_init_clean_reference', comparison)]}
    job = os.environ['SLURM_JOB_ID']
    write(BASE / f'teacher_BG_CPU_{job}.json', dict(utc=now(), status='completed_frozen_teacher_background_diagnostic',
        CPU_job=job, teacher_file_sha256=sha(ASSET/'model.safetensors'), source_readback_sha256=sha(proof),
        order=['external', 'wrist'], feature_comparisons=feature_comparisons, clean_reference=comparison, medians=medians,
        feature_cache_written=False, training_updates=0, new_rollouts=0,
        scope='Read-only analysis of previously exposed dev RGB. No fitting. The clean reference changes physical initialization.'))


if __name__ == '__main__':
    main()
