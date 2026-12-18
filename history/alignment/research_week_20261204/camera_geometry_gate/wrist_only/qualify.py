"""Fit clean-only single-view alternatives to the frozen joint scene readout."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from research_week_20261204.local_grasp_likelihood.geometry import fit, predict, project, sample_grid, target_density
from research_week_20261204.scene_visual.vision import estimate
from .. import qualify as previous


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'lock.json'
CAMERAS = ('external', 'wrist')
ARMS = ('joint', *CAMERAS)


def freeze():
    provenance = previous.read(previous.LOCK)
    assert provenance['original_clean_only'] and provenance['plus_rows'] == 0
    assert all(previous.sha(Path(path)) == digest for path, digest in provenance['sources'].items())
    files = [Path(__file__), HERE / 'protocol.md', HERE / 'QUALIFY.sbatch', previous.LOCK]
    previous.write(LOCK, dict(sources={str(path): previous.sha(path) for path in files}, views=list(CAMERAS),
                              split_counts=dict(training=308, validation=70), wrist_excess_cm_max=.25,
                              worst_task_excess_cm_max=1., plus_inputs=0, policy_rollouts=0))


def predictions(grids, poses, geometry, joint_model, labels, train, heldout):
    outputs = {episode: {arm: [] for arm in ARMS} for episode in heldout}
    trained = []
    for index, item in enumerate(joint_model):
        fitted = dict(name=item['name'], fixed=item['fixed'], mean=item['mean'])
        if item['fixed']:
            for episode in heldout:
                for arm in CAMERAS:
                    outputs[episode][arm].append(item['mean'])
        else:
            points = np.asarray(item['points'])
            targets = target_density(points, labels[:, index])
            prior = np.asarray(item['prior'])
            np.testing.assert_allclose(targets.mean(axis=0), prior, atol=1e-12, rtol=0)
            fitted.update(points=item['points'], prior=item['prior'])
            for camera_index, camera in enumerate(CAMERAS):
                design = {}
                for episode in train + heldout:
                    pixels, visible = project(points, poses[episode], geometry, camera)
                    design[episode] = sample_grid(grids[episode][camera_index], pixels, visible)
                coef = fit(np.stack([design[episode] for episode in train]), targets, prior)
                fitted[camera] = coef
                for episode in heldout:
                    outputs[episode][camera].append((predict(design[episode], prior, coef) @ points).tolist())
        trained.append(fitted)
    for episode in heldout:
        outputs[episode]['joint'] = estimate(grids[episode], poses[episode], geometry, joint_model, 'dino').tolist()
    return trained, outputs


def run():
    import h5py
    import torch
    from transformers import Dinov2WithRegistersModel
    from v150_clean_demo_physics.range_h5 import RangeFile
    from v315_raw_camera_probe_recovery.extract import teacher_grid
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    from wrappers.models import CurrentObservation

    lock, provenance = previous.read(LOCK), previous.read(previous.LOCK)
    assert lock['views'] == list(CAMERAS) and lock['plus_inputs'] == 0
    for source in (lock, provenance):
        assert all(previous.sha(Path(path)) == digest for path, digest in source['sources'].items())
    job = live_allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    encoder, loading = Dinov2WithRegistersModel.from_pretrained(str(previous.DINO), local_files_only=True, output_loading_info=True)
    assert not any(loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'))
    encoder.eval().requires_grad_(False).cuda()
    projection = torch.randn((768, 64), generator=torch.Generator().manual_seed(24601)).cuda() / 64**.5
    reduction = torch.randn((64, 32), generator=torch.Generator().manual_seed(26502)).cuda() / 32**.5
    input_plan = previous.read(previous.RAW)['tasks']
    camera = previous.read(previous.CALIBRATION)['camera_calibration']
    models = previous.read(previous.FITTED / 'models.json')
    ref = previous.read(previous.FITTED / 'validation_predictions.json')
    destination = HERE / f"GPU_{job['JobId']}"
    destination.mkdir()
    scores, trained, used = [], {}, set()
    with torch.inference_mode():
        for task, split in provenance['tasks'].items():
            task_dir = previous.BANK / f'task_{task}'
            receipt = previous.read(task_dir / 'verified.json')
            train, heldout = split['train'], split['validation']
            instruction = split['instruction']
            assert train == sorted(receipt['train_ids']) and heldout == sorted(receipt['val_ids']) and not set(train) & set(heldout)
            assert not set(train + heldout) & used
            used.update(train + heldout)
            bank = task_dir / 'library.npz'
            assert previous.sha(bank) == receipt['bank']
            with np.load(bank, allow_pickle=False) as archive:
                targets = np.stack([archive[f'e{episode}_points'] for episode in train])
            specification = input_plan[task]
            assert 'libero_10' in specification['url'].lower() and 'libero-plus' not in specification['url'].lower()
            grids, poses = {}, {}
            with RangeFile(specification['url'], byte_limit=256*1024**2) as stream, h5py.File(stream, 'r') as database:
                for sample in specification['samples']:
                    episode = sample['episode']
                    assert (episode in train and sample['split'] == 'train') or (episode in heldout and sample['split'] == 'validation')
                    demo = database['data'][sample['raw_demo']]
                    views = [np.ascontiguousarray(demo['obs/' + view][0][::-1, ::-1])
                             for view in ('agentview_rgb', 'eye_in_hand_rgb')]
                    poses[episode] = np.r_[demo['obs/ee_states'][0], demo['obs/gripper_states'][0]].astype(np.float32)
                    observation = CurrentObservation(*views, poses[episode], instruction)
                    grids[episode] = (teacher_grid(encoder, observation, projection) @ reduction).reshape(2, 14, 14, 32).cpu().numpy()
            assert set(grids) == set(train + heldout)
            trained[task], estimates = predictions(grids, poses, camera[instruction]['geometry'], models[task], targets, train, heldout)
            truth = previous.read(task_dir / 'validation_labels.json')
            movable = [not item['fixed'] for item in models[task]]
            for episode, values in estimates.items():
                np.testing.assert_allclose(values['joint'], ref[str(episode)]['dino'], atol=2e-6, rtol=0)
                error = {arm: float(100 * np.linalg.norm(np.asarray(values[arm])[movable] - np.asarray(truth[str(episode)])[movable], axis=1).mean())
                         for arm in ARMS}
                scores.append(dict(task=int(task), episode=episode, error_cm=error, estimates=values))
            print('verified clean single-view readout', task, len(train), len(heldout), flush=True)
    assert len(used) == 378 and len(scores) == 70
    means = {arm: float(np.mean([row['error_cm'][arm] for row in scores])) for arm in ARMS}
    excess = {task: float(np.mean([row['error_cm']['wrist'] - row['error_cm']['joint'] for row in scores if row['task'] == task]))
              for task in range(10)}
    passed = (means['wrist'] - means['joint'] <= lock['wrist_excess_cm_max']
              and max(excess.values()) <= lock['worst_task_excess_cm_max'])
    params, observations = destination / 'models.json', destination / 'clean_validation.json'
    previous.write(params, trained)
    previous.write(observations, dict(rows=scores, mean_cm=means, wrist_excess_cm_per_task=excess, passed_clean_screen=passed))
    previous.write(destination / 'verified.json', dict(lock=previous.sha(LOCK), job=job['JobId'],
                   sources={str(path): previous.sha(path) for path in (params, observations)}, training_episodes=308,
                   validation_episodes=70, clean_screen_passed=passed, plus_inputs=0, new_policy_rollouts=0))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run'))
    args = parser.parse_args()
    (freeze if args.mode == 'freeze' else run)()
