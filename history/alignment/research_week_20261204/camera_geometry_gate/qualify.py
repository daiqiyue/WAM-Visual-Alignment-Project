"""Fit the disagreement threshold and check it on disjoint original clean episodes."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from .score import fixtures, scene_score, view_evidence


HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
ALIGN = WEEK.parent
LOCK = HERE / 'clean_qualification_lock.json'
BANK = WEEK / 'scene_visual/bank_7557976'
FITTED = WEEK / 'scene_visual/GPU_7557977'
RAW = ALIGN / 'v320_contact_lead_visual_probe/plan.json'
CALIBRATION = ALIGN / 'v142_projected_grasp/completed.json'
SPLIT = ALIGN.parent / 'dataset_split_v3.json'
DINO = ALIGN / 'assets/facebook/dinov2-with-registers-base'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    with path.open('x') as handle:
        handle.write(json.dumps(value, indent=2, allow_nan=False) + '\n')


def freeze():
    fixtures()
    training = read(SPLIT)['episodes']
    names = {row['task_index']: row['instruction'] for row in training}
    splits = {row['episode_index']: (row['task_index'], row['split']) for row in training}
    raw = read(RAW)['tasks']
    calibration = read(CALIBRATION)
    assert calibration['used_original_clean_proprio_only'] and not calibration['used_Plus']
    assert set(names.values()) == set(calibration['camera_calibration']) and len(names) == 10
    receipt = read(FITTED / 'verified.json')
    sources = [Path(__file__), HERE / 'score.py', HERE / 'QUALIFY.sbatch', HERE / 'protocol.md',
               SPLIT, RAW, CALIBRATION, FITTED / 'verified.json', BANK / 'verified.json',
               ALIGN / 'v315_raw_camera_probe_recovery/extract.py', ALIGN / 'v150_clean_demo_physics/range_h5.py',
               WEEK / 'scene_visual/vision.py', WEEK / 'local_grasp_likelihood/geometry.py', *sorted(DINO.glob('*'))]
    for name in ('models.json', 'validation_predictions.json'):
        path = FITTED / name
        assert sha(path) == receipt['assets'][str(path)]
        sources.append(path)
    counts = Counter()
    tasks = {}
    for task in range(10):
        directory = BANK / f'task_{task}'
        approvals = read(directory / 'verified.json')
        selected = {key: approvals[f'{key}_ids'] for key in ('train', 'val')}
        table = raw[str(task)]
        train_labels = {(sample['episode'], sample['split']) for sample in table['samples']}
        assert train_labels == {(episode, splits[episode][1]) for key in selected for episode in selected[key]}
        assert all((sample['task'], sample['split']) == splits[sample['episode']] and sample['task'] == task
                   for sample in table['samples'])
        assert len(train_labels) == len(table['samples'])
        assert len({pair[0] for pair in train_labels}) == len(train_labels)
        assert not set(selected['train']) & set(selected['val'])
        assert 'libero_10' in table['url'].lower() and 'libero-plus' not in table['url'].lower()
        counts.update(split for _, split in train_labels)
        truth = directory / 'validation_labels.json'
        assert sha(truth) == approvals['labels']
        sources.extend((directory / 'verified.json', truth))
        tasks[str(task)] = dict(instruction=names[task], train=sorted(selected['train']), validation=sorted(selected['val']))
    assert counts == {'train': 308, 'validation': 70}
    write(LOCK, dict(utc=datetime.now(timezone.utc).isoformat(), tasks=tasks,
                     sources={str(path): sha(path) for path in sources}, quantile=.99,
                     admission=dict(clean_train_supported_min=220, clean_validation_supported_min=50,
                                    clean_validation_flags_max=2, mismatch_pairs_min=30,
                                    mismatch_increase_fraction_min=.60),
                     original_clean_only=True, plus_rows=0, optimizer_updates=0, policy_rollouts=0))


def summarize(rows, gate, quantile):
    train = [row['score'] for row in rows if row['split'] == 'train' and row['score'] is not None]
    validation = [row for row in rows if row['split'] == 'validation']
    supported = [row for row in validation if row['score'] is not None]
    threshold = float(np.quantile(train, quantile, method='higher')) if train else None
    flags = sum(row['score'] > threshold for row in supported) if threshold is not None else 0
    matched = [row for row in supported if row['different_clean_wrist_score'] is not None]
    increase = sum(row['different_clean_wrist_score'] > row['score'] for row in matched)
    pass_rules = dict(clean_train_supported=len(train) >= gate['clean_train_supported_min'],
                      clean_validation_supported=len(supported) >= gate['clean_validation_supported_min'],
                      clean_validation_false_flags=flags <= gate['clean_validation_flags_max'],
                      mismatch_sensitivity=len(matched) >= gate['mismatch_pairs_min'] and
                      increase / len(matched) >= gate['mismatch_increase_fraction_min'])
    return dict(threshold=threshold, clean_train_supported=len(train), clean_validation_supported=len(supported),
                clean_validation_flags=flags, mismatch_pairs=len(matched), mismatch_score_increased=increase,
                gate_results=pass_rules, passed_clean_screen=all(pass_rules.values()))


def evaluate(mode):
    import h5py
    import torch
    from transformers import Dinov2WithRegistersModel
    from research_week_20261204.scene_visual.vision import estimate
    from v150_clean_demo_physics.range_h5 import RangeFile
    from v315_raw_camera_probe_recovery.extract import teacher_grid
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    from wrappers.models import CurrentObservation

    lock = read(LOCK)
    assert lock['original_clean_only'] and lock['plus_rows'] == lock['optimizer_updates'] == lock['policy_rollouts'] == 0
    assert all(sha(Path(path)) == digest for path, digest in lock['sources'].items())
    allocation = live_allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    encoder, loading = Dinov2WithRegistersModel.from_pretrained(str(DINO), local_files_only=True, output_loading_info=True)
    assert not any(loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'))
    encoder.eval().requires_grad_(False).cuda()
    projection = torch.randn((768, 64), generator=torch.Generator().manual_seed(24601)).cuda() / 64**.5
    reduction = torch.randn((64, 32), generator=torch.Generator().manual_seed(26502)).cuda() / 32**.5
    raw = read(RAW)['tasks']
    camera = read(CALIBRATION)['camera_calibration']
    models = read(FITTED / 'models.json')
    predictions = read(FITTED / 'validation_predictions.json')
    directory = HERE / f"GPU_{allocation['JobId']}"
    directory.mkdir()
    rows = []
    with torch.no_grad():
        for task, record in lock['tasks'].items():
            instruction = record['instruction']
            train, validation = record['train'], record['validation']
            if mode == 'smoke':
                train, validation = train[:2], validation[:2]
            sample_by_episode = {entry['episode']: entry for entry in raw[task]['samples']}
            geometry, model = camera[instruction]['geometry'], models[task]
            labels = read(BANK / f'task_{task}/validation_labels.json')
            evidence = {}
            localization = {}
            with RangeFile(raw[task]['url'], byte_limit=256 * 1024**2) as stream, h5py.File(stream, 'r') as database:
                for episode in train + validation:
                    sample = sample_by_episode[episode]
                    demo = database['data'][sample['raw_demo']]
                    rgb = [np.ascontiguousarray(demo['obs/' + view][0][::-1, ::-1]) for view in ('agentview_rgb', 'eye_in_hand_rgb')]
                    pose = np.r_[demo['obs/ee_states'][0], demo['obs/gripper_states'][0]].astype(np.float32)
                    observation = CurrentObservation(*rgb, pose, instruction)
                    grid = (teacher_grid(encoder, observation, projection) @ reduction).reshape(2, 14, 14, 32).cpu().numpy()
                    evidence[episode] = view_evidence(grid, pose, geometry, model)
                    if episode in validation:
                        joint = estimate(grid, pose, geometry, model, 'dino')
                        np.testing.assert_allclose(joint, predictions[str(episode)]['dino'], atol=2e-6, rtol=0)
                        truth = np.asarray(labels[str(episode)])
                        moving = [not landmark['fixed'] for landmark in model]
                        localization[episode] = float(100 * np.linalg.norm(joint[moving] - truth[moving], axis=1).mean()) if any(moving) else None
            peers = dict(zip(validation, validation[1:] + validation[:1]))
            for episode in train + validation:
                row = dict(episode=episode, task=int(task), split=sample_by_episode[episode]['split'])
                row['score'], row['landmark_scores'] = scene_score(evidence[episode])
                if episode in peers:
                    row['different_clean_wrist_episode'] = peers[episode]
                    row['different_clean_wrist_score'], _ = scene_score(evidence[episode], evidence[peers[episode]])
                    row['joint_localization_error_cm'] = localization[episode]
                rows.append(row)
            print('verified original clean task', task, len(train), len(validation), flush=True)
            if mode == 'smoke':
                break
    assert len(rows) == len({row['episode'] for row in rows}) == (4 if mode == 'smoke' else 378)
    metrics = summarize(rows, lock['admission'], lock['quantile']) if mode == 'full' else {}
    write(directory / 'verified.json', dict(job=allocation['JobId'], mode=mode, lock=sha(LOCK), rows=rows, metrics=metrics,
                                           plus_rows=0, policy_rollouts=0, optimizer_updates=0))
    print(mode, metrics, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'smoke', 'full'))
    args = parser.parse_args()
    if args.command == 'freeze':
        freeze()
    else:
        evaluate(args.command)
