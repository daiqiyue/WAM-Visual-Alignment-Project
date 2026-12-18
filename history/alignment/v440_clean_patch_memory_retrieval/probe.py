"""Check clean patch retrieval on fixed, replayed LIBERO-Plus background states."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v33.common import ROOT as WORKSPACE, allocation, digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v325_temporal_background_causality import slots
from v332_spatial_teacher_transfer import probe as spatial
from . import retrieval


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
SPLIT = WORKSPACE / 'dataset_split_v3.json'
ARMS = ('native', 'matched_patch', 'shifted_patch')
read = spatial.read


def freeze():
    retrieval.fixture()
    locked = slots.checked()
    source = read(SPLIT)
    files = [Path(__file__), Path(retrieval.__file__), Path(slots.__file__),
             Path(slots.regional.__file__), slots.PLAN, slots.parent.OLD_ACTIONS, SPLIT,
             spatial.DINO3 / 'config.json', spatial.DINO3 / 'model.safetensors',
             ROOT / 'GPU.sbatch', ROOT / 'CPU.sbatch']
    roster = {}
    for split, count in (('train', 6), ('validation', 2)):
        roster[split] = []
        for task in range(10):
            eligible = [x for x in source['episodes'] if x['split'] == split and x['task_index'] == task and x['length'] >= 40]
            selected = sorted(eligible, key=lambda r: digest(['clean-patch-bank', r['episode_index']]))[:count]
            assert len(selected) == count
            for rank, ep in enumerate(selected):
                id_ = ep['episode_index']
                prefix = WORKSPACE / 'phase1/assets' / source['repo_id']
                files.append(prefix / f'data/chunk-000/episode_{id_:06}.parquet')
                for view in ('image', 'wrist_image'):
                    files.append(prefix / f'videos/chunk-000/observation.images.{view}/episode_{id_:06}.mp4')
                fraction = (.25, .50, .75)[rank % 3] if split == 'train' else (.25, .75)[rank]
                frame = int((ep['length'] - 8) * fraction)
                roster[split].append(dict(task=task, episode=id_, frame=frame, split=split))
    ids = [r['episode'] for rows in roster.values() for r in rows]
    assert len(ids) == len(set(ids)) == 80
    p = dict(reference=locked['identity_sha256'], checkpoint=locked['checkpoint'], parts=locked['parts'],
             leads=locked['leads'], roster=roster, alpha=retrieval.ALPHA, arms=ARMS, bank_diffusion_seed=7,
             sources={str(f): sha(f) for f in files}, training_updates=0, plus_reference_inputs=0,
             formal_holdout_accessed=False, bank_retention='process memory only',
             primary='per lead, first-four physical XYZ RMS to archived native clean plan, paired by state',
             comparison='match against native and shifted; on held clean use actual demonstrated actions',
             future_slots='native, byte unchanged; current external then current wrist match within each view')
    p['identity_sha256'] = digest(p)
    assert not PLAN.exists()
    write(PLAN, p)
    print('CLEAN_PATCH_MEMORY_LOCKED', p['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert p['alpha'] == retrieval.ALPHA
    assert all(sha(f) == h for f, h in p['sources'].items())
    return p


def observation(dataset, spec):
    from wrappers.models import CurrentObservation

    episode, frame = spec['episode'], spec['frame']
    meta = next(r for r in dataset.episodes if r['episode_index'] == episode)
    assert meta['task_index'] == spec['task'] and meta['split'] == spec['split']
    table, rgb = dataset.episode(episode)
    assert frame + 8 <= len(table)
    obs = CurrentObservation(rgb['image'][frame].copy(), rgb['wrist_image'][frame].copy(),
                             np.asarray(table.iloc[frame]['observation.state'], dtype=np.float32), meta['instruction'])
    truth = np.stack(table.iloc[frame:frame + 8]['action']) if spec['split'] == 'validation' else None
    dataset.episode.cache_clear()
    return obs, truth


def reference_bank(rt, encode, p, positions):
    import torch
    from v6.data import Windows

    data = Windows('train')
    output = {}
    bank_hash = hashlib.sha256()
    for task in range(10):
        specs = [r for r in p['roster']['train'] if r['task'] == task]
        descriptions, values = [], []
        for spec in specs:
            obs, _ = observation(data, spec)
            descriptions.append(encode(obs))
            values.append(torch.stack([v[0, positions] for v in slots.regional.memory(rt, obs, p['bank_diffusion_seed'])]))
        matrix, native_values = torch.stack(descriptions), torch.stack(values, dim=1)
        assert matrix.shape == (6, 2, 196, 768) and native_values.shape == (8, 6, 392, 2048)
        assert native_values.dtype == torch.bfloat16
        for tensor in (matrix, native_values):
            bank_hash.update(tensor.cpu().contiguous().view(torch.uint8).numpy().tobytes())
        output[task] = (matrix, native_values)
        print('CLEAN_PATCH_BANK_TASK', task, flush=True)
    return output, bank_hash.hexdigest()


def actions(rt, obs, seed, bank, positions, encode):
    import torch

    native = slots.regional.memory(rt, obs, seed)
    result = {'native': slots.regional.action(rt, obs, seed, native)}
    query = encode(obs)
    features, values = bank
    choices, similarities = [], []
    for shifted, arm in enumerate(ARMS[1:]):
        examples, scores = retrieval.select(query, features, shifted=bool(shifted))
        combined = retrieval.mix(native, values, examples, positions)
        assert all(torch.equal(source[:, 392:], after[:, 392:]) for source, after in zip(native, combined, strict=True))
        result[arm] = slots.regional.action(rt, obs, seed, combined)
        similarities.append(float(scores.median()))
        choices.append(examples)
    diagnostics = dict(matches_changed=float((choices[0] != choices[1]).float().mean()), match_similarities=similarities,
                       matches_per_reference=[torch.bincount(c, minlength=6).tolist() for c in choices])
    return {k: v.tolist() for k, v in result.items()}, diagnostics


def score_plus(part, folder, out, p, source, starts, archive, rt, encode, bank, positions):
    from wrappers.models import CurrentObservation

    results = {}
    old = read(slots.parent.OLD_ACTIONS)['rows']
    for case in p['parts'][part]:
        anchor = source['pairs'][case]
        instruction = starts['cases'][case]['actual']['instruction']
        assert instruction == starts['cases'][anchor]['actual']['instruction']
        with (np.load(folder / f'{anchor}.npz', allow_pickle=False) as clean,
              np.load(folder / f'{case}.npz', allow_pickle=False) as plus):
            for lead in p['leads']:
                key = f'{case}:{lead}'
                rec = old[key]
                slots.regional.check_pair((clean, plus), out, anchor, case, lead, rec, source, archive)
                obs = CurrentObservation(*(plus[f'{lead}_{k}'] for k in ('image', 'wrist', 'pose')), instruction)
                blocks, diagnostics = actions(rt, obs, rec['seed'], bank[rec['task']], positions, encode)
                np.testing.assert_array_equal(blocks['native'], rec['blocks']['ood'])
                results[key] = dict(task=rec['task'], lead=lead, seed=rec['seed'], physics=rec['exact_physics'],
                                    blocks=blocks, **diagnostics)
        if len(results) % 10 == 0:
            print('CLEAN_PATCH_BACKGROUND_ACTIONS', part, len(results), flush=True)
    return results


def score_clean(rt, encode, p, bank, positions, part):
    from v6.data import Windows

    data = Windows('validation')
    rows = []
    for spec in p['roster']['validation']:
        if spec['task'] % 2 == int(part):
            obs, truth = observation(data, spec)
            blocks, diagnostics = actions(rt, obs, p['bank_diffusion_seed'], bank[spec['task']], positions, encode)
            rows.append(dict(**spec, blocks=blocks, demonstrated=truth.tolist(), **diagnostics))
    return rows


def render(part, suite, path):
    with patch.object(slots, 'BASE', ROOT):
        slots.render(part, suite, path)


def run(part):
    import torch
    from v259_gallery_attention import probe as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    assert 'H100' in torch.cuda.get_device_name().upper()
    p, source = checked(), slots.checked()
    assert p['reference'] == source['identity_sha256']
    _, _, starts, archive = slots.replay.inputs(source['snapshot'])
    out = ROOT / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    with TemporaryDirectory(dir='/tmp', prefix='clean_patch_memory_') as work:
        for suite in ('clean', 'plus'):
            subprocess.run([sys.executable, '-B', '-u', '-m', __spec__.name, 'render', part, suite, work], check=True)
        receipts = {str(f): sha(f) for suite in ('clean', 'plus') for f in (out / suite).glob('*.json')
                    if f.stem in source['archive_render']}
        assert len(receipts) == 30
        assert all(source['sources'][source['archive_render'][Path(f).stem]] == h for f, h in receipts.items())
        task_spec = native.checked()
        checkpoint = task_spec['source_checkpoint']
        rt = slots.regional.restored(out, source, checkpoint, task_spec)
        fingerprint = FrozenCheckpointFingerprint()
        assert fingerprint(rt.model) == checkpoint['fingerprint'] and len(fingerprint.parameters) == 336
        rt.model.requires_grad_(False)
        encode = retrieval.encoder(spatial.DINO3)
        position_array = np.concatenate((slots.INDICES['current_external'], slots.INDICES['current_wrist']))
        assert np.array_equal(np.sort(position_array), slots.INDICES['current_both'])
        positions = torch.as_tensor(position_array, device='cuda')
        with torch.no_grad():
            bank, bank_hash = reference_bank(rt, encode, p, positions)
            held = score_clean(rt, encode, p, bank, positions, part)
            background = score_plus(part, Path(work), out, p, source, starts, archive, rt, encode, bank, positions)
        assert len(held) == 10 and len(background) == 40 and fingerprint(rt.model) == checkpoint['fingerprint']
    write(out / 'completed.json', dict(part=part, plan=p['identity_sha256'], bank_hash=bank_hash,
          checkpoint_fingerprint=checkpoint['fingerprint'], clean=held, plus=background, render_receipts=receipts,
          updates=0, new_rollouts=0, temporary_images_removed=not Path(work).exists()))


def metrics(blocks, target):
    y = np.asarray(target)
    assert y.shape == (8, 7) and np.isfinite(y).all()
    values = {}
    for arm in ARMS:
        x = np.asarray(blocks[arm])
        assert x.shape == y.shape and np.isfinite(x).all()
        values[arm] = dict(xyz=float(np.sqrt(np.mean((x[:4, :3] - y[:4, :3])**2))),
                           rotation=float(np.sqrt(np.mean((x[:4, 3:6] - y[:4, 3:6])**2))),
                           grip_disagree=int(np.count_nonzero((x[:, 6] >= .5) != (y[:, 6] >= .5))))
    return values


def summarize(rows):
    return {metric: {arm: dict(mean=float(np.mean([r[arm][metric] for r in rows])),
                              wins_vs_native=sum(r[arm][metric] < r['native'][metric] for r in rows),
                              losses_vs_native=sum(r[arm][metric] > r['native'][metric] for r in rows))
                     for arm in ARMS} for metric in ('xyz', 'rotation', 'grip_disagree')}


def audit(job0, job1):
    p, source = checked(), slots.checked()
    original = read(slots.parent.OLD_ACTIONS)['rows']
    plus, held, sources, banks = {}, [], {}, []
    for index, job in enumerate((job0, job1)):
        slurm_done(job)
        file = ROOT / f'GPU_{job}/completed.json'
        receipt = read(file)
        assert receipt['plan'] == p['identity_sha256'] and receipt['part'] == str(index)
        assert receipt['updates'] == receipt['new_rollouts'] == 0 and receipt['temporary_images_removed']
        assert len(receipt['render_receipts']) == 30
        for f, h in receipt['render_receipts'].items():
            assert sha(f) == h == source['sources'][source['archive_render'][Path(f).stem]]
        assert set(receipt['plus']) == {f'{c}:{t}' for c in p['parts'][str(index)] for t in p['leads']}
        assert not plus.keys() & receipt['plus'].keys()
        banks.append(receipt['bank_hash'])
        plus.update(receipt['plus'])
        held.extend(receipt['clean'])
        sources[str(file)] = sha(file)
    assert len(set(banks)) == 1 and set(plus) == set(original) and len(plus) == 80
    keys = ('episode', 'frame', 'task', 'split')
    assert Counter(tuple(q[k] for k in keys) for q in held) == Counter(tuple(q[k] for k in keys) for q in p['roster']['validation'])
    for key, row in plus.items():
        old = original[key]
        assert row['seed'] == old['seed'] and row['physics'] == old['exact_physics']
        assert row['blocks']['native'] == old['blocks']['ood']
        row['metrics'] = metrics(row['blocks'], old['blocks']['clean'])
    for row in held:
        row['metrics'] = metrics(row['blocks'], row['demonstrated'])
    plus_summary = {str(t): summarize([r['metrics'] for r in plus.values() if r['lead'] == t]) for t in p['leads']}
    clean_summary = summarize([r['metrics'] for r in held])
    output = ROOT / 'verified.json'
    assert not output.exists()
    write(output, dict(plan=p['identity_sha256'], bank_hash=banks[0], sources=sources,
                       plus_summary=plus_summary, clean_summary=clean_summary, plus=plus, clean=held,
                       bank_train_episodes=len(p['roster']['train']), updates=0, new_rollouts=0))
    print('CLEAN_PATCH_MEMORY_VERIFIED', plus_summary, clean_summary, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage', required=True)
    commands.add_parser('freeze')
    commands.add_parser('run').add_argument('part', choices=('0', '1'))
    r = commands.add_parser('render')
    r.add_argument('part', choices=('0', '1'))
    r.add_argument('suite', choices=('clean', 'plus'))
    r.add_argument('path')
    a = commands.add_parser('audit')
    a.add_argument('job0')
    a.add_argument('job1')
    args = vars(parser.parse_args())
    {'freeze': freeze, 'run': run, 'render': render, 'audit': audit}[args.pop('stage')](**args)
