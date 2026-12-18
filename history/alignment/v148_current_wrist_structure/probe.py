"""Test whether distributed current wrist structure distinguishes clean action matches."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load
from v98_native_relation_qualification.runtime import Runtime
from v100_native_relation_evaluation.inference import pinned_model
from v127_egocentric_geometry.qualify import wrist_delta
from v129_motion_correspondence.mine import PLAN as MATCHES
from v129_motion_correspondence.qualify import extra_memory


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
REPRESENTATIONS = ('current_relation', 'current_feature', 'temporal_delta')
ROLES = ('anchor', 'positive', 'negative')


def read(path):
    return json.loads(Path(path).read_text())


def current_cells(memory):
    batch, tokens, channels = memory.shape
    assert tokens == 784
    wrist = memory.reshape(batch, 2, 14, 28, channels)[:, 0, :, 14:].float()
    whitened = F.layer_norm(wrist, (channels,))
    return whitened.reshape(batch, 7, 2, 7, 2, channels).mean(dim=(2, 4)).reshape(batch, 49, channels)


def spatial_relation(cells):
    directions = F.normalize(cells, dim=-1, eps=1e-6)
    affinity = directions @ directions.transpose(1, 2)
    i, j = torch.triu_indices(49, 49, offset=1, device=cells.device)
    relations = affinity[:, i, j]
    return relations - relations.mean(dim=-1, keepdim=True)


def representations(memory):
    cells = current_cells(memory)
    values = (spatial_relation(cells), cells.flatten(1), wrist_delta(memory))
    return {key: F.normalize(v, dim=-1, eps=1e-6) for key, v in zip(REPRESENTATIONS, values, strict=True)}


def tensor_checks():
    rng = torch.Generator().manual_seed(148)
    features = torch.randn(1, 784, 16, generator=rng, requires_grad=True)
    comparison = torch.randn(1, 784, 16, generator=rng)
    raw = features.detach().reshape(1, 2, 14, 28, 16)
    modified = raw.clone()
    modified[:, 1] += 25
    modified[:, 0, :, :14] *= -7
    original = representations(features)
    assert all(torch.equal(original[k], representations(modified.flatten(1, 3))[k]) for k in REPRESENTATIONS[:2])
    cells = current_cells(features)
    rotated = cells.flip((-1,))
    assert torch.allclose(spatial_relation(cells), spatial_relation(rotated), atol=1e-6, rtol=1e-5)
    assert not torch.allclose(spatial_relation(cells), spatial_relation(cells.roll(1, dims=1)))
    assert original['current_relation'].shape == (1, 1176)
    target = representations(comparison)['current_relation']
    torch.sum(original['current_relation'] * target).backward()
    grad = features.grad.reshape_as(raw).abs().sum(dim=-1)
    assert not grad[:, 1].any() and not grad[:, 0, :, :14].any()
    assert bool((grad[:, 0, :, 14:] > 0).all())
    return dict(current_wrist_all_196=True, direct_future_and_external_gradient_zero=True,
                invariant_to_shared_channel_permutation=True, sensitive_to_grid_permutation=True)


def freeze():
    assert not PLAN.exists()
    source = read(MATCHES)
    assert source['identity_sha256'] == digest({k: v for k, v in source.items() if k != 'identity_sha256'})
    split = ROOT / 'dataset_split_v3.json'
    assert source['clean_only'] and not source['model_or_plus_data_read'] and source['split_sha256'] == sha(split)
    rows = dict(train=[r for r in source['records'] if 5000 <= r['index'] < 5064],
                validation=source['validation_records'])
    assert len(rows['train']) >= 32 and len(rows['validation']) == 141
    for split_name, group in rows.items():
        data = Windows(split_name)
        episodes = {r['episode_index'] for r in data.episodes}
        assert all(row['anchor'] == data.spec(row['index']) for row in group)
        assert all(row[role]['split'] == split_name and row[role]['episode_index'] in episodes
                   for row in group for role in ROLES)
    assert len({r['anchor']['episode_index'] for r in rows['validation']}) == 71
    assert {r['anchor']['task_index'] for r in rows['validation']} == set(range(10))
    _, cp = pinned_model('none')
    files = (Path(__file__), BASE / 'PROBE_GPU.sbatch', BASE / 'VERIFY_CPU.sbatch', BASE / 'verify.py', MATCHES, split,
             ROOT / 'alignment/v143_spatial_grasp_policy/GPU_ENV.sh',
             ROOT / 'alignment/src/runtime.py', ROOT / 'alignment/v3/runtime.py',
             ROOT / 'alignment/v129_motion_correspondence/qualify.py', ROOT / 'alignment/v127_egocentric_geometry/qualify.py')
    plan = dict(utc=now(), checkpoints=dict(native_5000=cp['sha256']), pairs=rows, representations=list(REPRESENTATIONS),
                seed_rule='1480000 + original mining index; shared exactly by anchor and both partners',
                primary_split='validation', primary_metric='task-macro fraction positive cosine > negative cosine',
                primary_comparison='current_relation minus temporal_delta; same rows and ten paired tasks',
                exploratory_comparison='current_feature, unfit 7x7 local descriptors',
                sources={str(path.relative_to(ROOT)): sha(path) for path in files}, tensor_checks=tensor_checks(),
                train_data='original clean LIBERO-10 only', optimizer_updates=0, new_rollouts=0, shared_bytes_written=0)
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(ROOT / f) == expected for f, expected in p['sources'].items())
    assert p['tensor_checks'] == tensor_checks()
    return p


@torch.no_grad()
def score(rt, data, pair):
    seed = 1480000 + pair['index']
    observed = [data.at(pair[role]) for role in ROLES]
    assert all(r['split'] == data.split for r in observed) and len({r['episode_index'] for r in observed}) == 3
    # The helper is the same native first video pass as the H17 action read; it exposes initial z for the equality test.
    outputs = [extra_memory(rt, r['current'], seed) for r in observed]
    assert torch.equal(outputs[0][1], outputs[1][1]) and torch.equal(outputs[0][1], outputs[2][1])
    anchor, pos, neg = (representations(h) for h, _ in outputs)
    metrics = {key: dict(positive=float(torch.sum(anchor[key] * pos[key])),
                         negative=float(torch.sum(anchor[key] * neg[key]))) for key in REPRESENTATIONS}
    assert all(np.isfinite(value) for m in metrics.values() for value in m.values())
    return dict(index=pair['index'], task=pair['anchor']['task_index'], anchor=observed[0]['key'],
                positive=observed[1]['key'], negative=observed[2]['key'], seed=seed, exact_triplet_noise=True,
                views=['external', 'wrist'], rgb_condition=[0], representations=metrics)


def run():
    fields = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    p = checked()
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'GPU_{job}'
    out.mkdir()
    model_plan, cp = pinned_model('none')
    assert cp['sha256'] == p['checkpoints']['native_5000']
    rt = Runtime(out / 'runtime', 'none', inference=True)
    receipt = load(cp['receipt'], rt, model_plan, opt=None)
    assert receipt['step'] == 5000 and receipt['coverage']['split'] == 'train'
    del receipt
    rt.model.eval()
    assert rt.teacher is None
    before = fingerprint(rt.model)
    first = p['pairs']['validation'][0]
    current = Windows('validation').at(first['anchor'])['current']
    seed = 1480000 + first['index']
    raw, _ = extra_memory(rt, current, seed)
    native, mapping = rt.action_conditioning_pass(current, seed)
    assert torch.equal(raw, native[17]) and not mapping['GT_future_in_condition']
    assert mapping['camera_order'] == ['external', 'wrist'] and mapping['latent_rgb_groups'] == [[0], [2, 4, 6, 8]]
    del raw, native
    rows = {}
    for split in ('validation', 'train'):
        data = Windows(split)
        group = rows[split] = []
        for pair in p['pairs'][split]:
            group.append(score(rt, data, pair))
            if len(group) % 20 == 0:
                print('CURRENT_WRIST_PROBE', split, len(group), flush=True)
        write(out / f'{split}.json', group)
    after = fingerprint(rt.model)
    assert before == after
    write(out / 'completed.json', dict(utc=now(), job=job, node=fields['NodeList'], plan=p['identity_sha256'],
          checkpoint=cp['sha256'], actual_start_and_end_model_fingerprint=before, unchanged=True,
          same_native_action_H17=True,
          measured={k: len(v) for k, v in rows.items()}, optimizer_updates=0, Plus_reads=0, new_rollouts=0,
          source_sha256={k: sha(out / f'{k}.json') for k in rows}))


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('--freeze', action='store_true')
    freeze() if cli.parse_args().freeze else run()
