"""Compare nested frozen wrist feature widths on original clean LIBERO-10."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from research_week_20261204.local_grasp_likelihood.geometry import fit, predict, project, sample_grid, target_density
from .. import qualify as source
from . import distillation, qualify as control


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'width_lock.json'
CONTROL = HERE / 'GPU_7586982'
WIDTHS = (32, 64, 768)


def freeze():
    data = source.read(source.LOCK)
    assert data['original_clean_only'] and data['plus_rows'] == 0
    distillation.verify_manifest(data)
    proof = source.read(CONTROL / 'verified.json')
    assert proof['lock'] == source.sha(control.LOCK) and proof['plus_inputs'] == 0
    distillation.verify_manifest(proof)
    sources = (Path(__file__), HERE / 'width_protocol.md', HERE / 'WIDTH.sbatch', Path(distillation.__file__),
               source.LOCK, control.LOCK, CONTROL / 'verified.json', CONTROL / 'clean_validation.json')
    source.write(LOCK, dict(sources={str(path): source.sha(path) for path in sources}, widths=list(WIDTHS),
                            wrist_excess_cm_max=.25, worst_task_excess_cm_max=1., plus_inputs=0,
                            training_episodes=308, validation_episodes=70, policy_rollouts=0))


def normalize_widths(joined, reduction):
    # The encoder centers the joined coordinates and applies a common per-token norm.
    # Dividing by the first branch's norm cancels it and keeps that branch's old scale.
    wrist64, wrist768 = joined.split((64, 768), dim=-1)
    norm = wrist64.norm(dim=-1, keepdim=True)
    assert (norm > 1e-8).all() and norm.isfinite().all()
    wrist64, wrist768 = wrist64 / norm, wrist768 / norm
    return wrist64 @ reduction, wrist64, wrist768


def fit_task(grids, poses, geometry, joint_model, labels, train, heldout):
    output = {episode: {str(width): [] for width in WIDTHS} for episode in heldout}
    models = []
    for index, joint in enumerate(joint_model):
        item = {key: joint[key] for key in ('name', 'fixed', 'mean')}
        if joint['fixed']:
            for episode in heldout:
                for width in WIDTHS:
                    output[episode][str(width)].append(joint['mean'])
        else:
            points = np.asarray(joint['points'])
            prior = np.asarray(joint['prior'])
            targets = target_density(points, labels[:, index])
            np.testing.assert_allclose(targets.mean(axis=0), prior, rtol=0, atol=1e-12)
            item.update(points=joint['points'], prior=joint['prior'])
            projection = {episode: project(points, poses[episode], geometry, 'wrist') for episode in train + heldout}
            for width_index, width in enumerate(WIDTHS):
                design = {episode: sample_grid(grids[episode][width_index], *projection[episode])
                          for episode in train + heldout}
                head = fit(np.stack([design[episode] for episode in train]), targets, prior)
                item[str(width)] = head
                for episode in heldout:
                    output[episode][str(width)].append((predict(design[episode], prior, head) @ points).tolist())
        models.append(item)
    return models, output


def run():
    import h5py
    import torch
    from transformers import Dinov2WithRegistersModel
    from v150_clean_demo_physics.range_h5 import RangeFile
    from v315_raw_camera_probe_recovery.extract import teacher_grid
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    from wrappers.models import CurrentObservation

    lock, data, baseline = source.read(LOCK), source.read(source.LOCK), source.read(CONTROL / 'verified.json')
    assert lock['plus_inputs'] == 0 and data['original_clean_only'] and lock['widths'] == list(WIDTHS)
    for manifest in (lock, data, baseline):
        distillation.verify_manifest(manifest)
    allocation = live_allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    encoder, loading = Dinov2WithRegistersModel.from_pretrained(str(source.DINO), local_files_only=True, output_loading_info=True)
    assert not any(loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'))
    encoder.eval().requires_grad_(False).cuda()
    first = torch.randn((768, 64), generator=torch.Generator().manual_seed(24601)).cuda() / 64**.5
    second = torch.randn((64, 32), generator=torch.Generator().manual_seed(26502)).cuda() / 32**.5
    projection = torch.cat((first, torch.eye(768, device=first.device)), dim=1)
    raw = source.read(source.RAW)['tasks']
    camera = source.read(source.CALIBRATION)['camera_calibration']
    joint_models = source.read(source.FITTED / 'models.json')
    reference = {row['episode']: row for row in source.read(CONTROL / 'clean_validation.json')['rows']}
    destination = HERE / f"width_GPU_{allocation['JobId']}"
    destination.mkdir()
    scores, trained, seen = [], {}, set()
    with torch.inference_mode():
        for task, split in data['tasks'].items():
            train, heldout = split['train'], split['validation']
            assert not (set(train) & set(heldout)) and not (set(train + heldout) & seen)
            seen.update(train + heldout)
            instruction = split['instruction']
            directory = source.BANK / f'task_{task}'
            receipt = source.read(directory / 'verified.json')
            bank = directory / 'library.npz'
            assert source.sha(bank) == receipt['bank'] and sorted(receipt['train_ids']) == train
            assert sorted(receipt['val_ids']) == heldout
            with np.load(bank, allow_pickle=False) as archive:
                labels = np.stack([archive[f'e{episode}_points'] for episode in train])
            spec = raw[task]
            assert 'libero_10' in spec['url'].lower() and 'libero-plus' not in spec['url'].lower()
            grids, poses = {}, {}
            with RangeFile(spec['url'], byte_limit=256*1024**2) as stream, h5py.File(stream, 'r') as database:
                for sample in spec['samples']:
                    episode = sample['episode']
                    assert ((episode in train and sample['split'] == 'train')
                            or (episode in heldout and sample['split'] == 'validation'))
                    demo = database['data'][sample['raw_demo']]
                    views = [np.ascontiguousarray(demo['obs/' + view][0][::-1, ::-1])
                             for view in ('agentview_rgb', 'eye_in_hand_rgb')]
                    poses[episode] = np.r_[demo['obs/ee_states'][0], demo['obs/gripper_states'][0]].astype(np.float32)
                    observation = CurrentObservation(*views, poses[episode], instruction)
                    wrist = teacher_grid(encoder, observation, projection)[1]
                    grids[episode] = [features.reshape(14, 14, width).cpu().numpy()
                                      for features, width in zip(normalize_widths(wrist, second), WIDTHS, strict=True)]
            assert set(grids) == set(train + heldout)
            trained[task], estimates = fit_task(grids, poses, camera[instruction]['geometry'], joint_models[task],
                                               labels, train, heldout)
            truth = source.read(directory / 'validation_labels.json')
            movable = [not entry['fixed'] for entry in joint_models[task]]
            for episode, values in estimates.items():
                old = reference[episode]
                assert old['task'] == int(task)
                np.testing.assert_allclose(values['32'], old['estimates']['wrist'], rtol=0, atol=2e-6)
                errors = {arm: float(100 * np.linalg.norm(np.asarray(predictions)[movable] -
                                                        np.asarray(truth[str(episode)])[movable], axis=1).mean())
                          for arm, predictions in values.items()}
                scores.append(dict(task=int(task), episode=episode, error_cm=dict(errors, joint=old['error_cm']['joint']),
                                   estimates=values))
            print('verified wrist width comparison', task, len(train), len(heldout), flush=True)
    assert len(seen) == 378 and len(scores) == 70 and {row['episode'] for row in scores} == set(reference)
    means = {arm: float(np.mean([row['error_cm'][arm] for row in scores])) for arm in (*map(str, WIDTHS), 'joint')}
    excess = {}
    qualifies = {}
    for width in map(str, WIDTHS[1:]):
        excess[width] = {task: float(np.mean([row['error_cm'][width] - row['error_cm']['joint']
                                            for row in scores if row['task'] == task])) for task in range(10)}
        qualifies[width] = (means[width] - means['joint'] <= lock['wrist_excess_cm_max']
                            and max(excess[width].values()) <= lock['worst_task_excess_cm_max'])
    selected = next((width for width in WIDTHS[1:] if qualifies[str(width)]), None)
    models, validation = destination / 'models.json', destination / 'clean_validation.json'
    source.write(models, trained)
    source.write(validation, dict(rows=scores, mean_cm=means, excess_cm_per_task=excess, passes=qualifies, selected_width=selected))
    source.write(destination / 'verified.json', dict(lock=source.sha(LOCK), job=allocation['JobId'],
                 sources={str(path): source.sha(path) for path in (models, validation)}, training_episodes=308,
                 validation_episodes=70, selected_width=selected, plus_inputs=0, new_policy_rollouts=0))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run'))
    args = parser.parse_args()
    (freeze if args.mode == 'freeze' else run)()
