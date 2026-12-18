"""Check frozen causal visual matching on uniformly sampled clean validation sequences."""

from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np

from v33.common import allocation, digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v477_visual_demo_phase import probe as compare


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
REFERENCE = compare.reference
STRIDE = 4
PARTS = 4
read = compare.read


def episode_video(repo, episode, view):
    return REFERENCE.WORKSPACE / 'phase1/assets' / repo / f'videos/chunk-000/observation.images.{view}/episode_{episode:06d}.mp4'


def timestamps(entry):
    return range(REFERENCE.LAG, entry['length'] - 7, STRIDE)


def records(entry):
    return [dict(episode=entry['episode_index'], task=entry['task_index'], split='validation', frame=frame)
            for frame in timestamps(entry)]


def freeze():
    assert not PLAN.exists()
    manifest = read(REFERENCE.SPLIT)
    prior = compare.ROOT / 'verified.json'
    frozen = read(prior)
    assert frozen['eligible'] and frozen['plus_fit_inputs'] == frozen['optimizer_updates'] == 0
    train = {r['episode_index'] for r in manifest['episodes'] if r['split'] == 'train'}
    episodes = [r for r in manifest['episodes'] if r['split'] == 'validation']
    assert len(train) == 308 and len(episodes) == 71
    assert all(r['episode_index'] not in train and len(timestamps(r)) > 0 for r in episodes)
    files = (Path(__file__), ROOT / 'GPU.sbatch', ROOT / 'CPU.sbatch', compare.PLAN, prior, Path(compare.__file__),
             Path(REFERENCE.__file__), Path(REFERENCE.teacher.__file__), REFERENCE.SPLIT,
             REFERENCE.teacher.DINO3 / 'model.safetensors', REFERENCE.teacher.DINO3 / 'config.json')
    repo = manifest['repo_id']
    locked_episodes = []
    for entry in episodes:
        episode = entry['episode_index']
        data = [REFERENCE.episode_file(repo, episode, 'data'),
                *(episode_video(repo, episode, v) for v in ('image', 'wrist_image'))]
        locked_episodes.append(dict(episode_index=episode, task_index=entry['task_index'], length=entry['length'],
                                    data={str(path): sha(path) for path in data}))
    plan = dict(identity_version=1, sources={str(path): sha(path) for path in files}, repo=repo,
                cohorts=[locked_episodes[k::PARTS] for k in range(PARTS)], stride=STRIDE, first=REFERENCE.LAG,
                selection='Use every fourth usable observation based solely on the manifest length. Keep all 71 held episodes.',
                phase_rule='Exactly v477. Earlier RGB/proprio only. Reference labels from original clean training episodes.',
                scoring='Read held action labels only after GPU features exist. Same open-start AUC and five-of-seven threshold.',
                eligibility='Visual/proprio causal adds >=5 hits without extra false alerts or lower AUC versus matched static visual/proprio.',
                train_episodes=308, validation_episodes=71, optimizer_updates=0, plus_fit_inputs=0, new_rollouts=0)
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)
    print('UNIFORM_VISUAL_PHASE_LOCKED', plan['identity_sha256'], sum(len(records(r)) for r in locked_episodes), flush=True)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({key: value for key, value in plan.items() if key != 'identity_sha256'})
    assert all(sha(path) == expected for path, expected in plan['sources'].items())
    return plan


def confirm_inputs(entry):
    assert all(sha(path) == expected for path, expected in entry['data'].items())


def run(part):
    import av
    import pandas as pd
    import torch
    from wrappers.models import CurrentObservation

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    plan = checked()
    manifest = read(REFERENCE.SPLIT)
    by_episode = {r['episode_index']: r for r in manifest['episodes'] if r['split'] == 'validation'}
    encoder = REFERENCE.teacher.model_loader('v3')
    destination = ROOT / f"GPU_{os.environ['SLURM_JOB_ID']}"
    destination.mkdir()
    rows, features, proprio = [], [], []
    for entry in plan['cohorts'][part]:
        confirm_inputs(entry)
        episode = entry['episode_index']
        actual = by_episode[episode]
        assert actual['length'] == entry['length'] and actual['task_index'] == entry['task_index']
        file = REFERENCE.episode_file(plan['repo'], episode, 'data')
        table = pd.read_parquet(file, columns=['observation.state'])
        states = np.stack(table['observation.state']).astype(np.float32)
        videos = {}
        for view in ('image', 'wrist_image'):
            with av.open(str(episode_video(plan['repo'], episode, view))) as stream:
                videos[view] = np.stack([frame.to_ndarray(format='rgb24') for frame in stream.decode(video=0)])
            assert len(videos[view]) == len(states) == entry['length']
        for row in records(entry):
            frame = row['frame']
            state = states[frame]
            observation = CurrentObservation(videos['image'][frame], videos['wrist_image'][frame],
                                             state, actual['instruction'])
            feature = encoder(observation)['edge_magnitude']
            assert feature.shape[0] == 2 and np.isfinite(feature).all()
            rows.append(row)
            features.append(feature)
            proprio.append(np.concatenate((state, state - states[frame - REFERENCE.LAG])))
        print('UNIFORM_VISUAL_PHASE_EPISODE', part, episode, len(rows), flush=True)
    archived = destination / 'features.npz'
    np.savez_compressed(archived, frame=np.stack(features), proprio=np.stack(proprio))
    write(destination / 'completed.json', dict(part=part, plan=plan['identity_sha256'], rows=rows,
                                               arrays_sha256=sha(archived), optimizer_updates=0, labels_read=False))


def audit(jobs):
    import pandas as pd

    plan = checked()
    original = read(compare.PLAN)
    assert len(set(jobs)) == PARTS
    archived, archived_rgb, archived_pose = compare.load_archive(original)
    train = [i for i, row in enumerate(archived) if row['split'] == 'train']
    rows, rgb, pose = [archived[i] for i in train], [archived_rgb[train]], [archived_pose[train]]
    proofs = {}
    for part, job in enumerate(jobs):
        slurm_done(job)
        src = ROOT / f'GPU_{job}/completed.json'
        feature_file = src.with_name('features.npz')
        proof = read(src)
        assert proof['part'] == part and proof['plan'] == plan['identity_sha256']
        assert proof['optimizer_updates'] == 0 and proof['labels_read'] is False
        assert proof['arrays_sha256'] == sha(feature_file)
        expected = []
        for entry in plan['cohorts'][part]:
            episode = entry['episode_index']
            data_file = REFERENCE.episode_file(plan['repo'], episode, 'data')
            assert sha(data_file) == entry['data'][str(data_file)]
            actions = np.stack(pd.read_parquet(data_file, columns=['action'])['action'])
            expected.extend(dict(**row, label=REFERENCE.label(actions, row['frame'])) for row in records(entry))
        assert [{k: v for k, v in row.items() if k != 'label'} for row in expected] == proof['rows']
        with np.load(feature_file, allow_pickle=False) as arrays:
            assert len(arrays['frame']) == len(arrays['proprio']) == len(expected)
            rgb.append(arrays['frame'])
            pose.append(arrays['proprio'])
        rows.extend(expected)
        proofs[str(src)] = sha(src)
    assert len({(r['episode'], r['frame']) for r in rows}) == len(rows)
    scored = compare.evaluate(rows, np.concatenate(rgb), np.concatenate(pose))
    summary = compare.score(scored)
    arm = summary['metrics']['visual_pose_causal']
    baseline = summary['metrics']['visual_pose']
    eligible = arm['hits'] >= baseline['hits'] + 5 and arm['false_alerts'] <= baseline['false_alerts'] and arm['auc'] >= baseline['auc']
    path = ROOT / 'verified.json'
    assert not path.exists()
    write(path, dict(plan=plan['identity_sha256'], proofs=proofs, metrics=summary, rows=scored, eligible=eligible,
                     held_episodes=len({r['episode'] for r in scored}), held_timestamps=len(scored),
                     optimizer_updates=0, plus_fit_inputs=0, new_rollouts=0))
    print('UNIFORM_VISUAL_PHASE_VERIFIED', summary, 'eligible', eligible, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest='stage', required=True)
    stages.add_parser('freeze')
    stages.add_parser('run').add_argument('part', type=int, choices=range(PARTS))
    stages.add_parser('audit').add_argument('jobs', nargs=PARTS)
    args = vars(cli.parse_args())
    {'freeze': freeze, 'run': run, 'audit': audit}[args.pop('stage')](**args)
