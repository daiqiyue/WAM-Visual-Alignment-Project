"""Fit a clean wrist readout with supervision from the frozen two-view posterior."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from research_week_20261204.local_grasp_likelihood.geometry import fit, predict, target_density
from research_week_20261204.scene_visual.vision import features
from .. import qualify as source
from . import qualify as control


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'distillation_lock.json'
CONTROL = HERE / 'GPU_7586982'
ARMS = ('joint', 'wrist', 'distilled_wrist')


def verify_manifest(manifest):
    assert all(source.sha(Path(path)) == digest for path, digest in manifest['sources'].items())


def freeze():
    data = source.read(source.LOCK)
    assert data['original_clean_only'] and data['plus_rows'] == 0
    verify_manifest(data)
    verify_manifest(source.read(control.LOCK))
    proof = source.read(CONTROL / 'verified.json')
    assert proof['lock'] == source.sha(control.LOCK) and proof['plus_inputs'] == 0
    verify_manifest(proof)
    files = (Path(__file__), HERE / 'distillation_protocol.md', HERE / 'DISTILL.sbatch', source.LOCK,
             control.LOCK, CONTROL / 'verified.json', CONTROL / 'clean_validation.json')
    source.write(LOCK, dict(sources={str(path): source.sha(path) for path in files}, teacher_fraction=.5,
                            training_episodes=308, validation_episodes=70, wrist_excess_cm_max=.25,
                            worst_task_excess_cm_max=1., plus_inputs=0, policy_rollouts=0))


def fit_readouts(grids, poses, geometry, joint_model, labels, train, heldout, fraction):
    predictions = {episode: {arm: [] for arm in ARMS} for episode in heldout}
    trained = []
    for index, joint in enumerate(joint_model):
        fitted = {key: joint[key] for key in ('name', 'fixed', 'mean')}
        if joint['fixed']:
            for episode in heldout:
                for arm in ARMS:
                    predictions[episode][arm].append(joint['mean'])
        else:
            points = np.asarray(joint['points'])
            prior = np.asarray(joint['prior'])
            direct = target_density(points, labels[:, index])
            np.testing.assert_allclose(direct.mean(axis=0), prior, rtol=0, atol=1e-12)
            # vision.features returns external channels followed by wrist channels.
            design = {episode: features(grids[episode], poses[episode], geometry, points)
                      for episode in train + heldout}
            training_design = np.stack([design[episode][:, 32:] for episode in train])
            teacher = np.stack([predict(design[episode], prior, joint['dino']) for episode in train])
            mixed = (1 - fraction) * direct + fraction * teacher
            np.testing.assert_allclose(mixed.sum(axis=1), 1., rtol=0, atol=1e-12)
            fitted.update(points=joint['points'], prior=joint['prior'],
                          wrist=fit(training_design, direct, prior),
                          distilled_wrist=fit(training_design, mixed, prior))
            for episode in heldout:
                joint_evidence = design[episode]
                predictions[episode]['joint'].append((predict(joint_evidence, prior, joint['dino']) @ points).tolist())
                for arm in ('wrist', 'distilled_wrist'):
                    wrist = joint_evidence[:, 32:]
                    predictions[episode][arm].append((predict(wrist, prior, fitted[arm]) @ points).tolist())
        trained.append(fitted)
    return trained, predictions


def run():
    import h5py
    import torch
    from transformers import Dinov2WithRegistersModel
    from v150_clean_demo_physics.range_h5 import RangeFile
    from v315_raw_camera_probe_recovery.extract import teacher_grid
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    from wrappers.models import CurrentObservation

    lock, data = source.read(LOCK), source.read(source.LOCK)
    assert lock['teacher_fraction'] == .5 and lock['plus_inputs'] == 0 and data['original_clean_only']
    for manifest in (lock, data, source.read(CONTROL / 'verified.json')):
        verify_manifest(manifest)
    job = live_allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    encoder, loading = Dinov2WithRegistersModel.from_pretrained(str(source.DINO), local_files_only=True, output_loading_info=True)
    assert not any(loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'))
    encoder.eval().requires_grad_(False).cuda()
    projection = torch.randn((768, 64), generator=torch.Generator().manual_seed(24601)).cuda() / 64**.5
    reduction = torch.randn((64, 32), generator=torch.Generator().manual_seed(26502)).cuda() / 32**.5
    input_plan = source.read(source.RAW)['tasks']
    camera = source.read(source.CALIBRATION)['camera_calibration']
    models = source.read(source.FITTED / 'models.json')
    reference = {row['episode']: row for row in source.read(CONTROL / 'clean_validation.json')['rows']}
    destination = HERE / f"distill_GPU_{job['JobId']}"
    destination.mkdir()
    scores, trained, used = [], {}, set()
    with torch.inference_mode():
        for task, split in data['tasks'].items():
            bank_dir = source.BANK / f'task_{task}'
            bank, validation = bank_dir / 'library.npz', bank_dir / 'validation_labels.json'
            receipt = source.read(bank_dir / 'verified.json')
            train, heldout = split['train'], split['validation']
            instruction = split['instruction']
            assert train == sorted(receipt['train_ids']) and heldout == sorted(receipt['val_ids'])
            assert not (set(train) & set(heldout)) and not (set(train + heldout) & used)
            used.update(train + heldout)
            assert source.sha(bank) == receipt['bank']
            with np.load(bank, allow_pickle=False) as archive:
                targets = np.stack([archive[f'e{episode}_points'] for episode in train])
            specification = input_plan[task]
            assert 'libero_10' in specification['url'].lower() and 'libero-plus' not in specification['url'].lower()
            grids, poses = {}, {}
            with RangeFile(specification['url'], byte_limit=256*1024**2) as stream, h5py.File(stream, 'r') as database:
                for sample in specification['samples']:
                    episode = sample['episode']
                    assert ((episode in train and sample['split'] == 'train')
                            or (episode in heldout and sample['split'] == 'validation'))
                    demo = database['data'][sample['raw_demo']]
                    views = [np.ascontiguousarray(demo['obs/' + view][0][::-1, ::-1])
                             for view in ('agentview_rgb', 'eye_in_hand_rgb')]
                    poses[episode] = np.r_[demo['obs/ee_states'][0], demo['obs/gripper_states'][0]].astype(np.float32)
                    observation = CurrentObservation(*views, poses[episode], instruction)
                    grids[episode] = (teacher_grid(encoder, observation, projection) @ reduction).reshape(2, 14, 14, 32).cpu().numpy()
            assert set(grids) == set(train + heldout)
            geometry = camera[instruction]['geometry']
            trained[task], estimates = fit_readouts(grids, poses, geometry, models[task], targets, train, heldout, lock['teacher_fraction'])
            truth = source.read(validation)
            movable = [not item['fixed'] for item in models[task]]
            for episode, values in estimates.items():
                baseline = reference[episode]
                assert baseline['task'] == int(task)
                for arm in ('joint', 'wrist'):
                    np.testing.assert_allclose(values[arm], baseline['estimates'][arm], rtol=0, atol=2e-6)
                error = {arm: float(100 * np.linalg.norm(np.asarray(values[arm])[movable] - np.asarray(truth[str(episode)])[movable], axis=1).mean())
                         for arm in ARMS}
                scores.append(dict(task=int(task), episode=episode, error_cm=error, estimates=values))
            print('verified distillation and matched wrist control', task, len(train), len(heldout), flush=True)
    assert len(used) == 378 and {row['episode'] for row in scores} == set(reference) and len(scores) == 70
    means = {arm: float(np.mean([row['error_cm'][arm] for row in scores])) for arm in ARMS}
    excess = {task: float(np.mean([row['error_cm']['distilled_wrist'] - row['error_cm']['joint']
                                  for row in scores if row['task'] == task])) for task in range(10)}
    passed = (means['distilled_wrist'] - means['joint'] <= lock['wrist_excess_cm_max']
              and max(excess.values()) <= lock['worst_task_excess_cm_max'])
    params, observations = destination / 'models.json', destination / 'clean_validation.json'
    source.write(params, trained)
    source.write(observations, dict(rows=scores, mean_cm=means, distilled_excess_cm_per_task=excess,
                                    passed_clean_screen=passed))
    source.write(destination / 'verified.json', dict(lock=source.sha(LOCK), job=job['JobId'],
                 sources={str(path): source.sha(path) for path in (params, observations)}, training_episodes=308,
                 validation_episodes=70, clean_screen_passed=passed, plus_inputs=0, new_policy_rollouts=0))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run'))
    args = parser.parse_args()
    (freeze if args.mode == 'freeze' else run)()
