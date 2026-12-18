"""Measure which clean demonstration patches receive the actual training weights."""
from pathlib import Path
from statistics import median
import os

import numpy as np
import torch
from torch.nn import functional as F

from v6.data import Windows
from v33.common import now, sha, write
from v113_grouped_patch_alignment.teacher import ASSET, FrozenPatchTeacher
from v114_dino_spatial_relation.objective import camera_time_groups

from .objective import patch_weights, unmatched_change
from .production import BASE, checked_plan


GRID = 14
OFFSETS = (0, 2, 4, 6, 8)
PATCHES = GRID*GRID


def rgb_change(current, future):
    """A simple mean-RGB local match used only as an independent diagnostic."""
    neighborhood = F.unfold(future, kernel_size=3, padding=1).reshape(1,3,9,PATCHES)
    valid = F.unfold(future.new_ones((1,1,GRID,GRID)), kernel_size=3,padding=1).bool()
    squared = (current.reshape(1,3,1,PATCHES)-neighborhood).square().mean(dim=1)
    return squared.masked_fill(~valid,torch.inf).amin(dim=1)[0].sqrt()


def across_patches(score, weighted, rim):
    n = PATCHES//4
    rgb_top = torch.zeros_like(weighted)
    rgb_top[score.argsort(descending=True,stable=True)[:n]] = True
    top_count = int(weighted.sum())
    assert top_count >= n
    return dict(top_teacher_count=top_count, top_RGB_count=n,
                top_RGB_overlap=int((weighted & rgb_top).sum()),
                top_RGB_selection_fraction=float((weighted & rgb_top).sum()/top_count),
                RGB_median_weighted=float(score[weighted].median()),
                RGB_median_other=float(score[~weighted].median()) if (~weighted).any() else None,
                rim_fraction_selected=float((weighted & rim).sum()/top_count))


@torch.no_grad()
def main():
    job = os.environ['SLURM_JOB_ID']
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    qualification = BASE/'qualification_plan.json'
    import json
    probe = json.loads(qualification.read_text())
    fit = checked_plan()
    ids = probe['clean_calibration_indices']
    assert len(ids)==8 and set(ids)<=set(fit['calibration_indices'])
    dataset = Windows('train')
    teacher = FrozenPatchTeacher('cpu')
    rim = torch.ones(GRID,GRID,dtype=torch.bool)
    rim[2:-2,2:-2] = False
    rim = rim.flatten()
    output = []
    for index in ids:
        sample = dataset.get(index)
        assert sample['split']=='train' and bool(sample['future_valid'].all())
        target, valid = teacher.targets(sample, dataset)
        assert valid.all()
        visual = F.normalize(camera_time_groups(target)[:,:,1],dim=-1)
        weights = patch_weights(visual,torch.tensor([True]),GRID)[0]
        assert torch.isin(weights,torch.tensor([1.,4.])).all()
        _, frames = dataset.episode(sample['episode_index'])
        rgb = torch.from_numpy(np.stack([frames['wrist_image'][sample['current_index']+delta] for delta in OFFSETS]))
        colors = F.adaptive_avg_pool2d(rgb.permute(0,3,1,2).float()/255.,(GRID,GRID))
        start, future = colors[:1], colors[1:].mean(dim=0,keepdim=True)
        masks = [weights[t]==4 for t in range(2)]
        scores = (rgb_change(start,future),rgb_change(future,start))
        novelty = (unmatched_change(visual[:,0],visual[:,1],GRID)[0],
                   unmatched_change(visual[:,1],visual[:,0],GRID)[0])
        both = int((masks[0] & masks[1]).sum())
        fields = [dict(across_patches(rgb_score,mask,rim),time=label,teacher_novelty_median=float(feat.median()),
                       high_weight_patch_indices=mask.nonzero().flatten().tolist())
                  for label,rgb_score,mask,feat in zip(('current','future'),scores,masks,novelty,strict=True)]
        output.append(dict(index=index,episode=sample['episode_index'],task=sample['task_index'],
                           frame=sample['current_index'],key=sample['key'],times=fields,
                           intersect_count=both, mask_IoU=both/int((masks[0]|masks[1]).sum())))
        print('CLEAN_WEIGHT_WINDOW',index,fields[0]['top_RGB_overlap'],fields[1]['top_RGB_overlap'],flush=True)
    fields = [r for each in output for r in each['times']]
    report = dict(utc=now(),status='actual_clean_teacher_weight_audit',CPU_job=job,CPU_step=os.environ.get('SLURM_STEP_ID'),
                  samples=output,clean_episodes=len({r['episode'] for r in output}),new_optimizer_updates=0,new_rollouts=0,
                  qualification_sha256=sha(qualification),objective_sha256=sha(BASE/'objective.py'),
                  teacher_sha256=sha(ASSET/'model.safetensors'),
                  mean_RIM_patch_proportion=float(rim.float().mean()),
                  median_selected_rim_fraction=median(r['rim_fraction_selected'] for r in fields),
                  median_selected_in_RGB_top_quarter=median(r['top_RGB_selection_fraction'] for r in fields),
                  median_T0_T1_mask_IoU=median(r['mask_IoU'] for r in output),
                  scope='FP32 CPU use of the frozen DINOv2 teacher on eight fixed clean windows. RGB local mean change is a visual proxy; no object-motion or policy attribution.')
    write(BASE/f'patch_weights_audit_{job}_{os.environ.get("SLURM_STEP_ID","standalone")}.json',report)


if __name__ == '__main__':
    main()
