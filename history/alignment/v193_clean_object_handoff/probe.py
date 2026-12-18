"""Measure next-object prediction from causal clean scene history and native memory."""

from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np

from . import mine
from v33.common import allocation, digest, now, sha, write


PLAN = mine.BASE / 'probe_plan.json'
LABELS = mine.BASE / 'external_context_coverage.json'
LAG = 8
ARMS = ('task_clock', 'proprio_history', 'current_memory', 'causal_memory')


def freeze():
    from v124_future_noise_medoid import screen

    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    labels = mine.read(LABELS)
    assert labels['only_original_clean'] and sha(mine.OUTPUT) == labels['strict_source_sha256']
    strict = mine.read(mine.OUTPUT)
    specs = {row['episode_index']: row for row in mine.read(mine.SPLIT)['episodes']}
    samples = {key: [] for key in ('train', 'validation')}
    for row in sorted(labels['pairs'], key=lambda r: r['episode']):
        episode, task, split = row['episode'], row['task_index'], row['split']
        spec = specs[episode]
        assert spec['split'] == split and spec['task_index'] == task
        goals = strict['coverage'][f't{task:02d}']['goals']
        pair = [dict(frame=row[key]['frame'], target=goals.index(row[key]['next_object'])) for key in ('earlier','later')]
        assert LAG <= pair[0]['frame'] < pair[1]['frame'] < spec['length'] and pair[0]['target'] != pair[1]['target']
        samples[split].append(dict(episode=episode, task=task, instruction=spec['instruction'], windows=pair))
    assert not {r['episode'] for r in samples['train']} & {r['episode'] for r in samples['validation']}
    assert [len(samples[key]) for key in ('train', 'validation')] == [115, 26]
    sources = (LABELS, mine.OUTPUT, mine.SPLIT, Path(__file__), mine.BASE/'PROBE_GPU.sbatch',
               mine.BASE/'audit.py', mine.BASE/'AUDIT_CPU.sbatch', screen.PLAN)
    p = dict(utc=now(), original_clean_only=True, samples=samples, lag=LAG, arms=list(ARMS),
             checkpoint_sha256=screen.checked()['checkpoint_sha256'], source_sha256={str(f): sha(f) for f in sources},
             primary='paired Brier loss for causal_memory against current_memory and proprio_history',
             scope='All selected episode-disjoint motion handoffs, no images beyond the scored frame')
    p['identity_sha256'] = digest(p)
    write(PLAN, p)


def feature_rows(runtime, dataset, sample, projection):
    import torch

    from v66_arps.state import current_camera_tokens
    from v128_clean_motion_prior.retrieval import motion, pose
    from wrappers.models import CurrentObservation

    episode, task = sample['episode'], sample['task']
    table, frames = dataset.episode(episode)
    own = {}
    task_indicator = np.eye(10, dtype=np.float32)[task]
    for window in sample['windows']:
        frame = window['frame']
        for when in (frame - LAG, frame):
            if when in own:
                continue
            row = table.iloc[when]
            assert int(row['frame_index']) == when and int(row['episode_index']) == episode
            prop = np.asarray(row['observation.state'], dtype=np.float32).copy()
            obs = CurrentObservation(frames['image'][when].copy(), frames['wrist_image'][when].copy(), prop, sample['instruction'])
            # Use a fixed video-noise draw within the clean episode when comparing observations.
            hidden, meta = runtime.action_conditioning_pass(obs, 193000 + episode)
            assert not meta['GT_future_in_condition'] and meta['camera_order'] == ['external','wrist']
            memory = runtime.memories(hidden, obs)[0]
            cells = current_camera_tokens(memory).reshape(2, 14, 14, 2048).float()
            pooled = cells.reshape(2, 2, 7, 2, 7, 2048).mean(dim=(2, 4)).reshape(8, 2048)
            norm = torch.nn.functional.layer_norm(pooled, (2048,))
            own[when] = prop, (norm @ projection).flatten().cpu().numpy()
        prop, memory = own[frame]
        past_prop, past_memory = own[frame - LAG]
        clock = np.array([np.log1p(frame)], dtype=np.float32)
        proprio = np.concatenate((pose(prop[None])[0], motion(prop[None], past_prop[None])[0]))
        base = np.concatenate((task_indicator, np.outer(task_indicator, clock).ravel()))
        state = np.r_[base, np.outer(task_indicator, proprio).ravel()]
        current = np.r_[state, memory, np.outer(task_indicator, memory).ravel()]
        change = memory - past_memory
        causal = np.r_[current, change, np.outer(task_indicator, change).ravel()]
        yield (base, state, current, causal)


def fit(features):
    from v170_clean_motion_presence.probe import logistic

    training, evaluation = features['train'], features['validation']
    predictions = {}
    for name in ARMS:
        x, y = training[name], evaluation[name]
        mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .015)
        predictions[name] = logistic((x - mean)/scale, training['targets'], (y - mean)/scale)
    return predictions


def summarize(outputs, samples):
    metrics = {}
    expected = np.array([[r['target'] for r in p['windows']] for p in samples])
    tasks = np.asarray([p['task'] for p in samples])
    assert (expected[:, 0] + expected[:, 1] == 1).all()
    for arm, arr in outputs.items():
        probability = np.asarray(arr).reshape(expected.shape)
        error = ((probability - expected)**2).mean(axis=1)
        correct = (probability >= .5) == expected
        by_task = {}
        for task in np.unique(tasks):
            mask = tasks == task
            by_task[str(task)] = dict(pairs=int(mask.sum()), both_correct=int(correct[mask].all(axis=1).sum()),
                                      brier=float(error[mask].mean()))
        metrics[arm] = dict(brier=float(error.mean()), correct=int(correct.sum()), both_correct=int(correct.all(axis=1).sum()),
                            paired_error=error.tolist(), by_task=by_task)
    return metrics


def run():
    import torch

    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v124_future_noise_medoid import screen

    device = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = mine.read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == wanted for path, wanted in p['source_sha256'].items()) and p['original_clean_only']
    base = screen.checked()
    assert base['checkpoint_sha256'] == p['checkpoint_sha256']
    job = os.environ['SLURM_JOB_ID']
    out = mine.BASE/f'GPU_{job}'
    out.mkdir()
    rt = screen.restore(out/'runtime', base)
    rt.model.eval()
    origin = fingerprint(rt.model)
    projection = (torch.randn(2048, 16, generator=torch.Generator().manual_seed(19301)) / 2048**.5).cuda()
    features = {}
    with torch.no_grad():
        for split, samples in p['samples'].items():
            ds = Windows(split)
            rows = []
            for n, sample in enumerate(samples, 1):
                rows.extend(feature_rows(rt, ds, sample, projection))
                if n % 20 == 0 or n == len(samples):
                    print(split, n, len(samples), flush=True)
            arms = {name: np.stack(value) for name, value in zip(ARMS, zip(*rows, strict=True), strict=True)}
            targets = [win['target'] for sample in samples for win in sample['windows']]
            features[split] = dict(arms, targets=np.array(targets, dtype=np.float64))
    assert rt.teacher is None and fingerprint(rt.model) == origin
    values = fit(features)
    evidence = out/'features.npz'
    np.savez_compressed(evidence, **{f'{split}_{key}': arr for split, arms in features.items() for key, arr in arms.items()})
    write(out/'completed.json', dict(job=job, utc=now(), node=device['NodeList'], plan=p['identity_sha256'],
          feature_sha256=sha(evidence), original_clean_only=True, no_future_input=True, policy_updates=0, new_rollouts=0,
          all_parameters_unchanged=True, probabilities={k: v.tolist() for k, v in values.items()},
          metrics=summarize(values, p['samples']['validation'])))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--freeze', action='store_true')
    freeze() if cli.parse_args().freeze else run()
