"""Check expanded physical support for DINOv3 retrieval at the native Cosmos interface."""

from argparse import ArgumentParser
from functools import lru_cache
import os
from pathlib import Path

import numpy as np

from v33.common import allocation, digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v440_clean_patch_memory_retrieval import probe as prior, retrieval
from v448_clean_pose_bank_support import probe as support


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
ARMS = ('native', 'sparse', 'state_matched', 'state_matched_shifted')
read = prior.read


def freeze():
    import pandas as pd

    states = [dict(episode=ep, state=[d, 0., 0., 0.]) for ep, d in ((1, .1), (1, .2), (2, .3), (3, .4))]
    chosen, _ = support.nearest(np.zeros(4), states, np.ones(4), 3)
    assert chosen == [0, 2, 3]
    old, pose = read(prior.PLAN), read(support.ROOT/'completed.json')
    p = read(support.PLAN)
    assert sha(support.PLAN) == pose['plan_sha256']
    split = read(support.SPLIT)
    scales = pose['scale']
    assert all(np.asarray(s).shape == (4,) and np.all(np.asarray(s) > 0) for s in scales.values())
    index, hold = [], list(old['roster']['validation'])
    fixed = {r['episode'] for r in hold}
    sources = {str(f): sha(f) for f in (Path(__file__), ROOT/'GPU.sbatch', ROOT/'CPU.sbatch',
               prior.PLAN, Path(prior.__file__), Path(retrieval.__file__), prior.slots.PLAN,
               support.PLAN, support.ROOT/'completed.json', Path(support.__file__), prior.ROOT/'verified.json')}
    for ep in split['episodes']:
        episode, length = ep['episode_index'], ep['length']
        task = ep['task_index']
        if ep['split'] not in ('train', 'validation'):
            continue
        f = support.data_path(split['repo_id'], episode)
        assert sha(f) == p['sources'][str(f)]
        sources[str(f)] = p['sources'][str(f)]
        if ep['split'] == 'train':
            data = pd.read_parquet(f, columns=['observation.state'])
            assert len(data) == length
            points = [int((length - 8)*frac) for frac in support.TRAIN_FRACTIONS]
            for frame, value in zip(points, support.descriptor(np.stack(data.iloc[points]['observation.state'])), strict=True):
                index.append(dict(episode=episode, frame=frame, task=task, split='train', state=value.tolist()))
        elif episode not in fixed:
            hold.append(dict(episode=episode, task=task, split='validation', frame=int((length - 8)*(.25 if episode%2 == 0 else .75))))
    assert len(hold) == 71 and len(index) == 1540 and len({r['episode'] for r in index}) == 308
    p = dict(sources=sources, index=index, hold=hold, scales=scales, previous_held=sorted(fixed), neighbors=6,
             sparse_refs=old['roster']['train'], checkpoint=old['checkpoint'], seed=old['bank_diffusion_seed'],
             eligible_data='Original clean LIBERO-10 training, with all validation episodes excluded from the index.',
             change='Select six unique clean demonstration episodes nearest in observed end effector XYZ and finger opening. The per-patch DINO match uses only those references.',
             invariants='Same six candidates per query, 0.25 mix, native action head, both current cameras, byte-identical future memory. Reference tensors stay in process with bounded storage.',
             metrics='First four XYZ and rotation, full eight gripper error versus demonstrations. Exact reproduction of all 20 earlier native and sparse matched plans.',
             arms=ARMS, plus_inputs=0, updates=0, new_rollouts=0)
    p['identity_sha256'] = digest(p)
    assert not PLAN.exists()
    write(PLAN, p)
    print('STATE_MATCHED_BANK_LOCKED', p['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(f) == h for f, h in p['sources'].items())
    return p


def images(dataset, spec):
    from wrappers.models import CurrentObservation

    episode, frame = spec['episode'], spec['frame']
    meta = next(r for r in dataset.episodes if r['episode_index'] == episode)
    assert meta['split'] == spec['split'] and meta['task_index'] == spec['task']
    table, rgb = dataset.episode(episode)
    obs = CurrentObservation(rgb['image'][frame].copy(), rgb['wrist_image'][frame].copy(),
                             np.asarray(table.iloc[frame]['observation.state'], dtype=np.float32), meta['instruction'])
    expected = np.stack(table.iloc[frame:frame + 8]['action']) if spec['split'] == 'validation' else None
    return obs, expected


def run():
    import torch
    from v6.data import Windows
    from v259_gallery_attention import probe as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    assert 'H100' in torch.cuda.get_device_name().upper()
    p = checked()
    out = ROOT/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    point = native.checked()
    checkpoint = point['source_checkpoint']
    rt = prior.slots.regional.restored(out, p, checkpoint, point)
    fingerprint = FrozenCheckpointFingerprint()
    assert fingerprint(rt.model) == checkpoint['fingerprint']
    rt.model.requires_grad_(False)
    teacher = retrieval.encoder(prior.spatial.DINO3)
    train, validation = Windows('train'), Windows('validation')
    positions = torch.as_tensor(np.concatenate((prior.slots.INDICES['current_external'], prior.slots.INDICES['current_wrist'])), device='cuda')
    seed = p['seed']

    @lru_cache(maxsize=24)
    def feature(episode, frame, task):
        obs, _ = images(train, dict(episode=episode, frame=frame, task=task, split='train'))
        train.episode.cache_clear()
        with torch.no_grad():
            values = prior.slots.regional.memory(rt, obs, seed)
            return teacher(obs), torch.stack([v[0, positions] for v in values])

    def bank(specs):
        rows = [feature(r['episode'], r['frame'], r['task']) for r in specs]
        assert len(rows) == p['neighbors']
        features, values = zip(*rows, strict=True)
        return torch.stack(features), torch.stack(values, dim=1)

    earlier = {r['episode']: r for r in read(prior.ROOT/'verified.json')['clean']}
    rows = []
    for task in range(10):
        options = [r for r in p['index'] if r['task'] == task]
        sparse = [r for r in p['sparse_refs'] if r['task'] == task]
        fixed = bank(sparse)
        scale = np.array(p['scales'][str(task)])
        for r in (r for r in p['hold'] if r['task'] == task):
            obs, target = images(validation, r)
            validation.episode.cache_clear()
            memory = prior.slots.regional.memory(rt, obs, seed)
            blocks = {'native': prior.slots.regional.action(rt, obs, seed, memory).tolist()}
            query = teacher(obs)
            eligible, distances = support.nearest(support.descriptor(obs.proprio), options, scale, p['neighbors'])
            dynamic = bank([options[i] for i in eligible])
            for arm, candidates in (('sparse', fixed), ('state_matched', dynamic), ('state_matched_shifted', dynamic)):
                keys, values = candidates
                hits, _ = retrieval.select(query, keys, shifted=arm.endswith('_shifted'))
                edited = retrieval.mix(memory, values, hits, positions)
                assert all(torch.equal(before[:, 392:], after[:, 392:]) for before, after in zip(memory, edited, strict=True))
                blocks[arm] = prior.slots.regional.action(rt, obs, seed, edited).tolist()
            if r['episode'] in earlier:
                old = earlier[r['episode']]
                assert old['frame'] == r['frame'] and old['task'] == task and old['demonstrated'] == target.tolist()
                assert blocks['native'] == old['blocks']['native'] and blocks['sparse'] == old['blocks']['matched_patch']
            rows.append(dict(**r, closest=float(distances[eligible[0]]), references=[{k:v for k,v in options[i].items() if k != 'state'} for i in eligible],
                             blocks=blocks, demonstrated=target.tolist()))
        print('STATE_MATCHED_BANK_TASK', task, len(rows), flush=True)
    assert len(rows) == 71 and fingerprint(rt.model) == checkpoint['fingerprint']
    write(out/'completed.json', dict(plan=p['identity_sha256'], rows=rows, unchanged_checkpoint=checkpoint['fingerprint'],
          cache=feature.cache_info()._asdict(), plus_inputs=0, updates=0, new_rollouts=0))


def audit(job):
    slurm_done(job)
    p = checked()
    data = ROOT / f'GPU_{job}/completed.json'
    receipt = read(data)
    assert receipt['plan'] == p['identity_sha256'] and receipt['updates'] == receipt['plus_inputs'] == receipt['new_rollouts'] == 0
    expected = {(r['episode'],r['frame'],r['task']) for r in p['hold']}
    assert len(receipt['rows']) == 71 and {(r['episode'],r['frame'],r['task']) for r in receipt['rows']} == expected
    train = {(r['episode'],r['frame'],r['task']) for r in p['index']}
    for r in receipt['rows']:
        selected = r['references']
        assert len({i['episode'] for i in selected}) == 6
        assert all((i['episode'], i['frame'], r['task']) in train for i in selected)
    errors = {arm: [] for arm in ARMS}
    for r in receipt['rows']:
        y = np.asarray(r['demonstrated'])
        assert y.shape == (8, 7) and np.isfinite(y).all()
        for arm in ARMS:
            x = np.asarray(r['blocks'][arm])
            assert x.shape == y.shape and np.isfinite(x).all()
            errors[arm].append([float(np.sqrt(np.mean((x[:4, sl] - y[:4, sl])**2))) for sl in (slice(0,3),slice(3,6))] +
                              [int(np.count_nonzero((x[:, 6] < .5) != (y[:, 6] < .5)))])
    score = {k: np.mean(v, axis=0).tolist() for k, v in errors.items()}
    out = ROOT/'verified.json'
    assert not out.exists()
    write(out, dict(plan=p['identity_sha256'], source=sha(data), scores=score, error_order=('xyz', 'rotation', 'gripper'),
                    independent_clean_episodes=71, updated=0, new_rollouts=0))
    print('STATE_MATCHED_BANK_VERIFIED', score, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage', required=True)
    commands.add_parser('freeze')
    commands.add_parser('run')
    commands.add_parser('audit').add_argument('job')
    a = vars(parser.parse_args())
    {'freeze': freeze, 'run': run, 'audit': audit}[a.pop('stage')](**a)
