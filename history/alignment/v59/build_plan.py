"""Bind a no-update native GPU check after actual clean projection review."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from v33.common import ROOT, digest, now, sha, write
from v6.data import Windows
from .target import geometry_target

BASE = Path(__file__).resolve().parent


def main():
    assert not (BASE / 'plan.json').exists()
    geometry = json.loads((ROOT / 'alignment/v58/results/summary.json').read_text())
    review = json.loads((ROOT / 'alignment/v58/visual_review.json').read_text())
    assert geometry['status'] == 'completed_CPU_geometry_feasibility_not_policy' and review['all10panels_viewed']
    calibration = {str(c['train_task_index']): c for c in geometry['calibrations']}
    train, validation = Windows('train'), Windows('validation')
    # Actual Parquet tables; no video decode needed for this loss-label test.
    train.episode = lambda ep: (pd.read_parquet(train.root / f'data/chunk-000/episode_{ep:06d}.parquet'), None)
    indices, checks = [], []
    for index in range(64):
        spec = train.spec(index)
        table, _ = train.episode(spec['episode_index'])
        t = spec['frame']
        item = dict(episode_index=spec['episode_index'], current_index=t, task_index=spec['task_index'],
                    key=f"episode{spec['episode_index']}:frame{t}",
                    current=SimpleNamespace(proprio=np.asarray(table.iloc[t]['observation.state'], dtype=np.float32)),
                    future_valid=np.array([t+off < len(table) for off in [2,4,6,8]]))
        before = torch.get_rng_state()
        target, valid, record = geometry_target(item, train, calibration, 'cpu')
        assert torch.equal(before, torch.get_rng_state())
        assert not target.requires_grad and bool(torch.isfinite(target).all())
        # Independent K * inverse(camera_to_world) projection agreement.
        c = calibration[str(spec['task_index'])]
        future = np.r_[record['future_EEF_world'], 1.]
        camera = np.linalg.inv(np.asarray(c['camera_to_world_opencv'])) @ future
        pixel = np.asarray(c['K']) @ camera[:3]
        if camera[2] > 0:
            assert np.allclose(pixel[:2]/pixel[2], record['future_opencv_pixel'], atol=1e-9, rtol=0)
        checks.append(dict(index=index, valid=valid, sample=item['key'], future_in_image=record['in_image'],
                           target_sum=float(target.sum()), CPU_Torch_RNG_unchanged=True))
        if valid:
            indices.append(index)
        if len(indices) == 16:
            break
    assert len(indices) == 16
    val_indices = []
    for task in range(10):
        position = next(i for i, ep in enumerate(validation.episodes) if ep['task_index'] == task)
        val_indices += [2*position, 2*position+1]
    assert len(set(val_indices)) == 20
    # Existing full frozen C0/runtime/attention contracts, unchanged.
    original = json.loads((ROOT / 'alignment/v56/execution_plan.json').read_text())
    sources = dict(original['sources'])
    paths = [ROOT / 'alignment/v56/execution_plan.json', ROOT / 'alignment/v58/results/summary.json',
             ROOT / 'alignment/v58/visual_review.json', ROOT / 'alignment/v58/completed.json']
    paths += list(BASE.glob('*.py')) + list(BASE.glob('*.sbatch'))
    for p in paths:
        sources[str(p.relative_to(ROOT))] = sha(p)
    value = dict(created_utc=now(), train_indices=indices, validation_indices=val_indices,
        selection='First16 geometrically eligible clean train windows among first64native sampler indices; eligibility only, no loss/outcome selection.20heldout windows=2fractions from firstepisode of each10task.',
        CPU_label_checks=checks, source_geometry_plan_sha256=geometry['plan_sha256'],
        target='Existingclean train proprioXYZ at +2 projected inT0external; gaussian1patch; horizontalreflection relative to robosuiteOpenCV helper; futureXYZ loss-only.',
        matched_control='Uniform196 distribution with identical future/visibility eligibility and identical calibrated coefficient; existingv56uniform is context only ifmaskdiffers.',
        additional_information='Officialclean camera calibration metadata, beyond8Ddatasetproprio. No Plus states/images or generatedRGB. Not objectmask/contact supervision or pureTheia-only alignment.',
        target_auxiliary_gradient_ratio=.1, calibration_rule='Samev54rule: min of action-reader/video medians, aiming0.1nativeaction+video gradient; training16only, heldoutnotfit. Pointteacherloss retained but excluded fromthisdefined calibration denominator.',
        sources=sources, new_optimizer_updates=0, new_rollouts=0, policy_training_admitted=False,
        sampler='Original4Euler/replan8/8x7; no actionposition/timestep/normalization changes.',
        shared_cap_bytes=400000000000, new_shared_reserve_bytes=5000000,
        conditional_existing_pipeline_with_this_probe_bytes=390197328983,
        excluded_GPU_nodes=original['excluded_GPU_nodes'],
        execution='AllocatedH100 arithmeticprobe/stagedverifiedC0; no optimizer; preserve failures, no blindretry.')
    value['identity_sha256'] = digest(value)
    write(BASE / 'plan.json', value)
    print(json.dumps(dict(plan_sha256=value['identity_sha256'], train_indices=indices,
                          validation_indices=val_indices, source_count=len(sources))))


if __name__ == '__main__':
    main()
