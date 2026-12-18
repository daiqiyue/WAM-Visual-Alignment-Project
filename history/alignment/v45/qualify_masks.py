"""Clean-only CPU inspection of proposed temporal saliency weights; no training."""
from pathlib import Path
import csv
import hashlib
import json
import os
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoImageProcessor
os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v45_qualification')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v6.data import Windows
from v33.common import ROOT, SHARED, digest, now, sha, write
from v34 import safe_storage

BASE = ROOT / 'alignment/v45'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v45_motion_weighting/clean_mask_qualification_v1'
CACHE = ROOT / 'alignment/v6/cache/theia/c91c89f743135cbc'


def main():
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    plan = json.loads((BASE / 'qualification_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    safe_storage.BASE = BASE; safe_storage.storage_check(50_000_000)
    ASSETS.mkdir(parents=True, exist_ok=False)
    (BASE / 'mask_qualification').symlink_to(ASSETS, target_is_directory=True)
    data = Windows('train')
    processor = AutoImageProcessor.from_pretrained(str(ROOT / 'alignment/v6/assets/theia_backbone'), local_files_only=True)
    identity = json.loads((CACHE / 'identity.json').read_text())
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    assert identity_hash[:16] == CACHE.name
    rows = []; cache_sources = {}; image_sets = []
    for index in plan['train_indices']:
        spec = data.spec(index); _, frames = data.episode(spec['episode_index'])
        cameras = []
        for view, camera in enumerate(['image', 'wrist_image']):
            current = spec['frame']; future = min(current + 2, len(frames[camera]) - 1)
            images = [frames[camera][current], frames[camera][future]]
            pixels = processor(images=images, return_tensors='pt')['pixel_values']
            assert pixels.shape == (2, 3, 224, 224)
            score = (pixels[1] - pixels[0]).square().mean(0).reshape(14, 16, 14, 16).mean(dim=(1, 3))
            clipped = torch.clamp(score, max=torch.quantile(score, .9))
            fallback = float(clipped.mean()) < 1e-8 or future != current + 2
            weights = torch.ones_like(clipped) if fallback else .5 + .5 * clipped / clipped.mean()
            assert abs(float(weights.mean()) - 1) < 1e-5
            features = []
            for frame, image in zip([current, future], images):
                path = CACHE / f'train_e{spec["episode_index"]}_f{frame}_v{view}.pt'
                assert path.exists(), 'No new teacher model/encoding fallback: ' + str(path)
                value = torch.load(path, map_location='cpu', weights_only=False)
                assert value['teacher_identity'] == identity_hash
                assert value['rgb_sha256'] == hashlib.sha256(image.tobytes()).hexdigest()
                features.append(value['feature'].float()); cache_sources[str(path)] = sha(path)
            semantic_change = 1 - F.cosine_similarity(features[0], features[1], dim=-1)
            peak = score.flatten().topk(49).indices
            motion_mass = float(score.flatten()[peak].sum() / score.sum()) if float(score.sum()) > 0 else None
            rows.append(dict(index=index, episode_index=spec['episode_index'], task_index=spec['task_index'], frame=current,
                camera=['external', 'wrist'][view], valid_future=future == current + 2,
                RGB_motion_mean=float(score.mean()), top25percent_RGB_motion_mass=motion_mass,
                Theia_semantic_change_mean=float(semantic_change.mean()),
                proposed_weight_min=float(weights.min()), proposed_weight_max=float(weights.max()),
                proposed_weight_mean=float(weights.mean()), fallback_uniform=fallback,
                proposed_training_use='weight external only; wrist kept uniform',
                weight_map=weights.tolist(), RGB_motion_map=score.tolist(), semantic_change_map=semantic_change.tolist()))
            rgb = ((pixels.permute(0, 2, 3, 1) * .5 + .5).clamp(0, 1)).numpy()
            cameras.append(dict(rgb=rgb, weights=weights.numpy(), change=semantic_change.numpy(), score=score.numpy()))
        image_sets.append((index, spec, cameras))
    assert len({r['task_index'] for r in rows}) == 10
    for task in range(10):
        chosen = [r for r in image_sets if r[1]['task_index'] == task]
        assert len(chosen) == 2
        fig, axes = plt.subplots(4, 4, figsize=(10, 10), layout='constrained')
        for block, (index, spec, cameras) in enumerate(chosen):
            for view, camera in enumerate(cameras):
                ax = axes[block * 2 + view]
                ax[0].imshow(camera['rgb'][0]); ax[1].imshow(camera['rgb'][1])
                ax[2].imshow(camera['rgb'][0]); ax[2].imshow(camera['weights'], cmap='magma', alpha=.65, extent=(0, 223, 223, 0), vmin=.5)
                ax[3].imshow(camera['change'], cmap='magma', vmin=0, vmax=max(float(np.quantile(camera['change'], .95)), 1e-8))
                for a in ax:
                    a.set_xticks([]); a.set_yticks([])
                ax[0].set_ylabel(f"e{spec['episode_index']}:f{spec['frame']}\n" + ['external', 'wrist'][view], fontsize=8)
        for ax, title in zip(axes[0], ['Current RGB', 'RGB +2', 'RGB motion weighting overlay', 'Theia semantic change']):
            ax.set_title(title, fontsize=9)
        fig.suptitle(f'Clean training task {task} / first two fixed sampler windows\nWrist maps are diagnostic only; proposed loss keeps wrist uniform', fontsize=10)
        fig.savefig(ASSETS / f'task{task}.png', dpi=130); plt.close(fig)
    with (ASSETS / 'per_window_camera.csv').open('w') as stream:
        columns = [k for k in rows[0] if not k.endswith('_map')]
        writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader()
        writer.writerows({k: row[k] for k in columns} for row in rows)
    assert not torch.cuda.is_initialized()
    write(ASSETS / 'summary.json', dict(status='completed_requires_AI_visual_review_before_training', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'], training_windows=20, training_episodes=len({r['episode_index'] for r in rows}),
        RGB_images=80, camera_rows=40, rows=rows, teacher_cache_sources=cache_sources, GPU_compute=False,
        teacher_model_loaded=False, new_teacher_encodings=0, new_training_updates=0, new_policy_rollouts=0,
        unproven_hypothesis='Motion-focused absolute Theia alignment may emphasize manipulation regions without regressing a tiny temporal vector. Wrist camera motion makes uncorrected wrist saliency questionable; it remains uniform.',
        constraints='No Plus images or perturbation operators used. Qualitative masks are not ground-truth object masks or a proven robustness mechanism. No automatic training admission.'))


if __name__ == '__main__':
    main()
