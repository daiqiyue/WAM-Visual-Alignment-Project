"""Screen per-view spatial centering on fixed observations without training."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

from v33.common import ROOT, digest, now, sha, write
from v113_grouped_patch_alignment.diagnose_teacher_background import extract
from v113_grouped_patch_alignment.teacher import ASSET, FrozenPatchTeacher
from v116_view_intervention.common import LOCK as OBSERVATIONS, CATEGORIES


BASE = Path(__file__).resolve().parent
VARIANTS = ('raw_affinity', 'centered_affinity')
VIEWS = ('external', 'wrist')


def matrices(patches):
    assert patches.shape[:2] == (2, 196) and patches.ndim == 3
    patches = patches.float()
    assert torch.isfinite(patches).all()
    spatial_residual = F.normalize(patches - patches.mean(dim=1, keepdim=True), dim=-1)
    keep = ~torch.eye(196, dtype=torch.bool, device=patches.device)
    raw = F.normalize(patches, dim=-1)
    return {variant: (value @ value.transpose(1, 2))[:, keep]
            for variant, value in zip(VARIANTS, (raw, spatial_residual), strict=True)}


def differences(left, right):
    return {variant: dict(zip(VIEWS, (left[variant]-right[variant]).square().mean(dim=1).sqrt().tolist(),
                              strict=True)) for variant in VARIANTS}


def main():
    job = os.environ['SLURM_JOB_ID']
    assert not torch.cuda.is_available()
    torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']))
    scientific = json.loads((BASE/'plan.json').read_text())
    assert digest({k: v for k,v in scientific.items() if k != 'identity_sha256'}) == scientific['identity_sha256']
    assert all(sha(ROOT/name) == value for name,value in scientific['sources'].items())
    source = json.loads(OBSERVATIONS.read_text())
    pairs = source['pairs']
    assert len(pairs) == 120 and all(pair['exact_physical_pair'] for pair in pairs)
    assert Counter(row['category'] for row in pairs) == {name: 40 for name in CATEGORIES}
    assert len(source['cases']) == 140
    assert sha(ASSET/'model.safetensors') == scientific['teacher_weights_sha256']
    teacher = FrozenPatchTeacher('cpu')
    features = {}
    for case, observation in source['cases'].items():
        path = Path(observation['obs'])
        assert path.name == 'first_current_before_guard.npz' and sha(path) == observation['obs_sha256']
        features[case] = matrices(extract(teacher, path.parent))
        assert len(features) <= 140
        if len(features) % 20 == 0:
            print('EXTRACTED_OBSERVATIONS', len(features), flush=True)
    clean = {task: differences(features[f'clean_t{task:02d}_i07'], features[f'clean_t{task:02d}_i08'])
             for task in range(10)}
    grouped = defaultdict(list)
    for pair in pairs:
        row = {key: pair[key] for key in ('case_id', 'clean_case_id', 'category', 'task_index')}
        value = differences(features[row['case_id']], features[row['clean_case_id']])
        denominator = clean[row['task_index']]
        assert all(denominator[v][c] > 1e-6 for v in VARIANTS for c in VIEWS)
        ratio = {v: {c: value[v][c]/denominator[v][c] for c in VIEWS} for v in VARIANTS}
        grouped[row['category']].append(dict(**row, ood_RMS=value, ood_over_clean_init_RMS=ratio))
    summary = {}
    for category, rows in grouped.items():
        by_view = {}
        for camera in VIEWS:
            by_view[camera] = dict(median_ood_shift={v: median(r['ood_RMS'][v][camera] for r in rows) for v in VARIANTS},
                median_ood_over_clean_shift={v: median(r['ood_over_clean_init_RMS'][v][camera] for r in rows) for v in VARIANTS},
                lower_ood_over_clean_ratio=sum(r['ood_over_clean_init_RMS']['centered_affinity'][camera]
                                              < r['ood_over_clean_init_RMS']['raw_affinity'][camera] for r in rows))
        summary[category] = by_view
    wrist = summary['Background Textures']['wrist']
    ratio = wrist['median_ood_over_clean_shift']
    criterion = scientific['wrist_background_criterion']
    supported = (ratio['centered_affinity'] <= criterion['max_centered_to_raw_median_ratio'] * ratio['raw_affinity']
                 and wrist['lower_ood_over_clean_ratio'] >= criterion['min_improved_pairs'])
    assert all(sha(ROOT/name) == value for name,value in scientific['sources'].items())
    result = dict(utc=now(), status='completed_read_only_centering_screen', CPU_job=job, cases=len(features),
                  same_physics_OOD_pairs=len(pairs), training_updates=0, new_rollouts=0, features_saved=False,
                  plan_sha256=scientific['identity_sha256'], all_categories=summary, paired_rows=dict(grouped),
                  clean_between_initializations=clean, wrist_background_criterion_met=supported,
                  evidence_scope='Exposed observations only. No training or checkpoint selection using these images.')
    write(BASE/f'CPU_{job}.json', result)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
