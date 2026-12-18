"""CPU exact layout/value/RNG/eviction checks on fixed train and heldout windows."""
import hashlib
import json
import os
from pathlib import Path
import random
import numpy as np
import torch
from v6.data import Windows
from v6.teachers import arrange_patches, identity_hash
from v33.common import ROOT, digest, now, sha, write
from v34.verify_training import same_values
from .teacher import ReadOnlyTheiaTeacher

BASE = Path(__file__).resolve().parent


def state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state())


def main():
    torch.set_num_threads(1)
    plan = json.loads((BASE / 'plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    before = state()
    teacher = ReadOnlyTheiaTeacher(device='cpu')
    assert same_values(before, state()) and teacher.model is None
    coverage = json.loads((ROOT / 'alignment/storage_refresh_20261116_v2/result.json').read_text())
    assert coverage['clean20k_readonly_cache_complete']
    rows, targets = [], {}
    for split, indices in [('train', list(range(16))), ('validation', plan['validation_indices'])]:
        data = Windows(split)
        for index in indices:
            item = data.get(index)
            before = state()
            result = teacher.targets(item, data)
            assert same_values(before, state()) and result.shape == (1, 784, 768)
            assert result.dtype == torch.float32 and not result.requires_grad
            # Independent direct path reproduces the old target-cache loader.
            _, frames = data.episode(item['episode_index'])
            values = []
            for offset in [0, 2]:
                for view, camera in enumerate(['image', 'wrist_image']):
                    frame = min(item['current_index'] + offset, len(frames[camera]) - 1)
                    path = teacher.reference_root / f"{split}_e{item['episode_index']}_f{frame}_v{view}.pt"
                    payload = torch.load(path, map_location='cpu', weights_only=False)
                    assert payload['rgb_sha256'] == hashlib.sha256(frames[camera][frame].tobytes()).hexdigest()
                    assert payload['teacher_identity'] == identity_hash(teacher.identity)
                    values.append(payload['feature'])
            direct = arrange_patches(torch.stack(values).reshape(2, 2, 14, 14, 768)).float()
            assert torch.equal(result, direct)
            targets[(split, index)] = result.clone()
            rows.append(dict(split=split, index=index, sample=item['key'], target_exact=True,
                             RNG_unchanged=True, RAM_entries=len(teacher.features)))
    assert teacher.misses > 64 and len(teacher.features) <= 64
    data = Windows('train')
    for index in range(4):
        before = state()
        assert torch.equal(teacher.targets(data.get(index), data), targets[('train', index)])
        assert same_values(before, state())
    result = dict(status='completed_CPU_readonly_teacher_interface', utc=now(),
                  CPU_job=os.environ['SLURM_JOB_ID'], plan_sha256=plan['identity_sha256'],
                  fixed_windows=rows, after_eviction_exact=True, constructor_and_targets_RNG_unchanged=True,
                  all36_targets_equal_original_cache_layout_and_values=True,
                  no_live_teacher_model=True, teacher_cost=teacher.cost(),
                  no_new_features_written=True, new_GPU_compute=0, new_rollouts=0,
                  policy_training_admitted=False,
                  limitation='Does not rerun the encoder or claim all64024 payloads checked. Prior GPUv54/v55 liveencoder-cache equality and future per-read RGB/identity checks remain required.')
    write(BASE / 'result.json', result)
    write(BASE / 'completed.json', dict(status='completed', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
          result_sha256=sha(BASE / 'result.json')))
    print(json.dumps({k: result[k] for k in ['status', 'all36_targets_equal_original_cache_layout_and_values',
                                           'after_eviction_exact', 'teacher_cost']}))


if __name__ == '__main__':
    main()
