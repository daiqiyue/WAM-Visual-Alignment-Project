"""Read actual native video tokens used by the first action reader."""

import os

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v124_future_noise_medoid import screen as policy

from .data import BASE, DIM, GRID, SEED, SHIFT, checked, self_test


def grids(memory, projection):
    import torch.nn.functional as F

    assert memory.shape == (1, 784, 2048)
    current = memory.reshape(2, GRID, 2, GRID, 2048)[0].permute(1, 0, 2, 3).reshape(2, GRID**2, 2048).float()
    reduced = F.layer_norm(current, (2048,)) @ projection
    return F.normalize(reduced - reduced.mean(dim=1, keepdim=True), dim=-1)


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v157_clean_carried_regions.probe import assert_reader

    node = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    self_test()
    plan = checked()
    point = policy.checked()
    assert point['checkpoint_sha256'] == plan['checkpoint_sha256']
    split = ('train', 'validation')[int(os.environ['SLURM_ARRAY_TASK_ID'])]
    job = os.environ['SLURM_JOB_ID']
    out = BASE/f'GPU_{job}_{split}'
    out.mkdir()
    runtime = policy.restore(out/'runtime', point)
    runtime.model.eval().requires_grad_(False)
    assert runtime.teacher is None
    initial = fingerprint(runtime.model)
    windows = Windows(split)
    projection = torch.randn((2048,DIM),generator=torch.Generator().manual_seed(SEED)).cuda()/DIM**.5
    features, shifted_features, coordinates = [], [], []
    with torch.no_grad():
        for i, spec in enumerate(plan['rows'][split]):
            window = spec['window']
            item = windows.at(window)
            seed = 176000+10000*window['episode_index']+window['frame']
            obs = item['current']
            hidden, meta = runtime.action_conditioning_pass(obs, seed)
            assert not meta['GT_future_in_condition'] and meta['camera_order'] == ['external','wrist']
            memory = runtime.memories(hidden, obs)[0]
            if i == 0:
                assert_reader(runtime, item, seed, memory)
            actual = grids(memory, projection)
            shifted = actual.reshape(2,GRID,GRID,DIM).roll(SHIFT, dims=(1,2)).reshape_as(actual)
            for view, rows in spec['pairs'].items():
                camera = int(view)
                pair = np.asarray(rows)
                ip, im = torch.as_tensor(pair[:, :2],device=actual.device,dtype=torch.long).unbind(dim=-1)
                features.extend((actual[camera,ip]-actual[camera,im]).cpu().numpy())
                shifted_features.extend((shifted[camera,ip]-shifted[camera,im]).cpu().numpy())
                coordinates.extend((i,camera,int(p),int(n)) for p,n,_ in rows)
            if (i+1)%100 == 0:
                print('PERSISTED_WINDOW_COUNT_PENDING_FINAL',split,i+1,flush=True)
    assert fingerprint(runtime.model)==initial
    path = out/'pair_features.npz'
    np.savez_compressed(path, features=np.asarray(features), shifted=np.asarray(shifted_features), coordinates=np.asarray(coordinates))
    assert len(coordinates)==plan['coverage'][split]['pairs']
    write(out/'completed.json', dict(utc=now(), job=job, node=node['NodeList'], plan=plan['identity_sha256'], split=split,
                row_sha=digest(plan['rows'][split]), archive=str(path), sha256=sha(path), original_clean_only=True,
                actual_first_reader_verified=True, weights_unchanged=True, policy_updates=0, new_rollouts=0))


if __name__ == '__main__':
    run()
