"""Fixed clean-only readout diagnostic; no optimizer, rollout, or teacher model."""
from pathlib import Path
import hashlib
import json
import os
import random
import numpy as np
import torch
from v33.common import ROOT, digest, now, sha, write
from v34 import safe_storage
from v6.data import Windows
from v6.checkpoint import load
from v6.teachers import arrange_patches
from v44.common import allocation
from v44.runtime import Runtime
from v44.losses import time_view

BASE = ROOT / 'alignment/v44'
HERE = BASE / 'diagnostics'
OUT = HERE / 'noise_decomposition_result'


def cached_target(item, data, identity, sources):
    cache = ROOT / 'alignment/v6/cache/theia/c91c89f743135cbc'
    _, frames = data.episode(item['episode_index'])
    values = []
    for offset in [0, 2]:
        for view, camera in enumerate(['image', 'wrist_image']):
            frame = item['current_index'] + offset
            assert frame < len(frames[camera])
            path = cache / f"{item['split']}_e{item['episode_index']}_f{frame}_v{view}.pt"
            assert path.exists(), 'No online teacher or cache-miss fallback: ' + str(path)
            value = torch.load(path, map_location='cpu', weights_only=False)
            assert value['teacher_identity'] == identity
            assert value['rgb_sha256'] == hashlib.sha256(frames[camera][frame].tobytes()).hexdigest()
            assert value['feature'].shape == (14, 14, 768)
            sources[str(path)] = sha(path)
            values.append(value['feature'])
    return arrange_patches(torch.stack(values).reshape(2, 2, 14, 14, 768)).cuda().float()


@torch.no_grad()
def main():
    allocation()
    plan = json.loads((HERE / 'noise_decomposition_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    review = json.loads((BASE / 'fit4096_review.json').read_text())
    assert review['all340_parameters_optimizer_RNG_nextupdate_verified']
    assert not review['extended_train_delta_below_null'] and review['main_training_not_admitted']
    assert not OUT.exists()
    OUT.mkdir()
    safe_storage.BASE = HERE
    safe_storage.storage_check(10_000_000)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    runtime = Runtime(OUT / 'runtime', inference=True, arm='delta')
    assert runtime.teacher is None
    runtime.model.eval()
    floors = torch.tensor(json.loads((BASE / 'calibration.json').read_text())['target_RMS_floor_per_camera'], device='cuda')
    cache_identity = json.loads((ROOT / 'alignment/v6/cache/theia/c91c89f743135cbc/identity.json').read_text())
    teacher_hash = hashlib.sha256(json.dumps(cache_identity, sort_keys=True).encode()).hexdigest()
    assert teacher_hash[:16] == 'c91c89f743135cbc'
    data = {split: Windows(split) for split in ['train', 'validation']}
    rows = []; cached_sources = {}
    for endpoint in [0, 4096]:
        if endpoint:
            checkpoint = Path(plan['checkpoint'])
            assert sha(checkpoint) == plan['checkpoint_sha256'] == review['checkpoint_sha256']
            state = load(checkpoint, runtime)
            assert state['step'] == 4096 and len(state['parameters']) == 340
            for name, parameter in runtime.model.named_parameters():
                if parameter.requires_grad:
                    assert torch.equal(parameter.cpu(), state['parameters'][name]), name
            del state
        for split, indices in [('train', plan['train_indices']), ('validation', plan['validation_indices'])]:
            for index in indices:
                item = data[split].get(index)
                assert bool(item['future_valid'][0])
                predictions = []; seeds = []
                for repeat in range(4):
                    seed = 900 + index + repeat * 100000
                    features, _ = runtime.action_conditioning_pass(item['current'], seed)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        prediction = runtime.model.alignment_projector(features[17])
                    values = time_view(prediction.float())
                    delta = values[:, 1] - values[:, 0]
                    predictions.append(delta[0].clone()); seeds.append(seed)
                    if split == 'train' and index == 0 and repeat == 0:
                        repeated, _ = runtime.action_conditioning_pass(item['current'], seed)
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            again = runtime.model.alignment_projector(repeated[17])
                        assert torch.equal(prediction, again), 'Same explicit noise must reproduce readout'
                    del features
                # Ground-truth futures are read only after all policy-path forwards.
                teacher = time_view(cached_target(item, data[split], teacher_hash, cached_sources))
                target = (teacher[:, 1] - teacher[:, 0])[0]
                denominator = torch.maximum(target.square().mean(dim=(1, 2)).sqrt(), floors)
                predicted = torch.stack(predictions) / denominator[None, :, None, None]
                target = target / denominator[:, None, None]
                mean = predicted.mean(0)
                bias = (mean - target).square().mean(dim=(1, 2))
                variance = (predicted - mean[None]).square().mean(dim=(0, 2, 3))
                mse = (predicted - target[None]).square().mean(dim=(0, 2, 3))
                assert torch.allclose(mse, bias + variance, rtol=1e-5, atol=1e-5)
                row = dict(endpoint=endpoint, split=split, index=index, sample=item['key'], noise_seeds=seeds,
                    per_camera_MSE=mse.cpu().tolist(), per_camera_squared_bias=bias.cpu().tolist(),
                    per_camera_noise_variance=variance.cpu().tolist(),
                    per_camera_prediction_RMS=predicted.square().mean(dim=(0, 2, 3)).sqrt().cpu().tolist(),
                    per_camera_zero_change_MSE=target.square().mean(dim=(1, 2)).cpu().tolist())
                rows.append(row)
                with (OUT / 'rows.jsonl').open('a') as stream:
                    stream.write(json.dumps(row) + '\n')
                print(json.dumps(row), flush=True)
                del predictions, predicted, prediction, values, teacher
    aggregate = []
    for endpoint in [0, 4096]:
        for split in ['train', 'validation']:
            subset = [r for r in rows if r['endpoint'] == endpoint and r['split'] == split]
            metrics = {field: np.mean([r[field] for r in subset], axis=0).tolist() for field in
                ['per_camera_MSE', 'per_camera_squared_bias', 'per_camera_noise_variance',
                 'per_camera_prediction_RMS', 'per_camera_zero_change_MSE']}
            aggregate.append(dict(endpoint=endpoint, split=split, windows=len(subset), metrics=metrics))
    write(OUT / 'summary.json', dict(status='completed', utc=now(), GPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'], rows=rows, aggregate=aggregate, teacher_cache_sources=cached_sources,
        teacher_model_loaded=False, new_teacher_encodings=0, new_training_updates=0, new_policy_rollouts=0,
        same_noise_repeat_exact=True, model_precision_unchanged=True,
        interpretation='Finite four-noise bias/variance decomposition of H17 projected temporal differences on4train/20heldout clean windows. Not a convergence proof, causal explanation, or control score. No new method or automatic training admission.'))


if __name__ == '__main__':
    main()
