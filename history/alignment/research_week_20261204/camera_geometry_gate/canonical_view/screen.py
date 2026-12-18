"""Measure clean-reference camera canonicalization before any policy rollout."""

from argparse import ArgumentParser
import csv
from pathlib import Path

import cv2
import numpy as np

from research_week_20261204.scene_visual.vision import estimate
from .. import qualify as source
from .geometry import IDENTITY, INNER, correction, fixture, map_points, nearest_template, warp_rgb


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'screen_lock.json'
ROTATION = np.deg2rad(9)
COS, SIN = np.cos(ROTATION), np.sin(ROTATION)
MOTIONS = dict(translation=[[1., 0., .115], [0., 1., -.080], [0., 0., 1.]],
               rotation=[[COS, -SIN, .5 * (1 - COS + SIN)], [SIN, COS, .5 * (1 - COS - SIN)], [0., 0., 1.]],
               perspective=[[.98, -.055, -.055], [.035, 1.015, .055], [-.16, .095, 1.]])
GATE = dict(synthetic_mean_cm_improvement_min=.10, synthetic_improved_cases_min=32,
            clean_mean_cm_loss_max=.10, clean_interventions_max=2)


def verify(manifest):
    assert all(source.sha(Path(path)) == sha for path, sha in manifest['sources'].items())


def freeze():
    fixture()
    original = source.read(source.LOCK)
    verify(original)
    assert original['original_clean_only'] and original['plus_rows'] == 0
    cohorts = {task: dict(references=info['train'][:8], probes=info['validation'][:2])
               for task, info in original['tasks'].items()}
    assert len({episode for group in cohorts.values() for ids in group.values() for episode in ids}) == 100
    sources = (Path(__file__), HERE / 'geometry.py', HERE / 'protocol.md', HERE / 'CANONICAL.sbatch', source.LOCK)
    source.write(LOCK, dict(sources={str(path): source.sha(path) for path in sources},
                            cohorts=cohorts, motions=MOTIONS, gate=GATE, plus_inputs=0, optimizer_updates=0,
                            planned_clean_probes=20, planned_synthetic_probes=60, planned_policy_rollouts=0))
    print('Locked 80 original training references and 20 held-out original clean episodes', source.sha(LOCK))


def load_frames(spec, cohort):
    import h5py
    from v150_clean_demo_physics.range_h5 import RangeFile

    reference, probe = set(cohort['references']), set(cohort['probes'])
    assert not reference & probe
    assert 'libero_10' in spec['url'].lower() and 'libero-plus' not in spec['url'].lower()
    frames = {}
    with RangeFile(spec['url'], byte_limit=256*1024**2) as stream, h5py.File(stream, 'r') as database:
        for row in spec['samples']:
            episode = row['episode']
            if episode not in reference | probe:
                continue
            assert row['split'] == ('train' if episode in reference else 'validation')
            assert episode not in frames
            demo = database['data'][row['raw_demo']]
            exterior, wrist = (np.ascontiguousarray(demo['obs/' + view][0][::-1, ::-1])
                               for view in ('agentview_rgb', 'eye_in_hand_rgb'))
            proprio = np.r_[demo['obs/ee_states'][0], demo['obs/gripper_states'][0]].astype(np.float32)
            assert exterior.shape == wrist.shape == (128, 128, 3)
            frames[episode] = exterior, wrist, proprio
    assert set(frames) == reference | probe
    return frames


def make_encoder():
    import torch
    from torch.nn import functional as F
    from transformers import Dinov2WithRegistersModel
    from v315_raw_camera_probe_recovery.extract import teacher_grid
    from wrappers.models import CurrentObservation

    model, loading = Dinov2WithRegistersModel.from_pretrained(str(source.DINO), local_files_only=True,
                                                             output_loading_info=True)
    assert not any(loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'))
    model.eval().requires_grad_(False).cuda()
    identity = torch.eye(768, device='cuda')
    projection = torch.randn((768, 64), generator=torch.Generator().manual_seed(24601)).cuda() / 8
    reduction = torch.randn((64, 32), generator=torch.Generator().manual_seed(26502)).cuda() / 32**.5

    def describe(exterior, wrist, pose, instruction):
        with torch.inference_mode():
            unit = teacher_grid(model, CurrentObservation(exterior, wrist, pose, instruction), identity)
            small = F.normalize(unit @ projection, dim=-1) @ reduction
            return unit.cpu().numpy(), small.reshape(2, 14, 14, 32).cpu().numpy()

    return describe


def predict_probe(episode, frame, describe, templates, model, cameras, baseline):
    exterior, wrist, pose = frame
    descriptor, clean_grid = describe(exterior, wrist, pose)
    reference = nearest_template(descriptor[1], {key: value[1] for key, value in templates.items()})
    assert reference != episode
    cached_clean = np.asarray(baseline['dino'])
    np.testing.assert_allclose(estimate(clean_grid, pose, cameras, model, 'dino'), cached_clean,
                               atol=2e-6, rtol=0)
    cases = []
    for name, motion in [('clean', IDENTITY), *MOTIONS.items()]:
        motion = np.asarray(motion)
        image = exterior if name == 'clean' else warp_rgb(exterior, motion)
        observed, raw_grid = (descriptor, clean_grid) if name == 'clean' else describe(image, wrist, pose)
        np.testing.assert_array_equal(observed[1], descriptor[1])
        template_matrix, template = correction(observed[0], templates[reference][0])
        same_matrix, same = correction(observed[0], descriptor[0])
        oracle_matrix = np.linalg.inv(motion)
        estimates = {}
        for arm, matrix in (('raw', IDENTITY), ('template', template_matrix), ('same_image', same_matrix),
                            ('known_inverse', oracle_matrix)):
            grid = raw_grid if np.array_equal(matrix, IDENTITY) else describe(warp_rgb(image, matrix), wrist, pose)[1]
            np.testing.assert_array_equal(grid[1], clean_grid[1])
            estimates[arm] = estimate(grid, pose, cameras, model, 'dino').tolist()
        displaced_points = map_points(INNER, motion)
        mapping_error = {arm: float(np.linalg.norm(map_points(displaced_points, matrix) - INNER, axis=1).mean())
                         for arm, matrix in (('raw', IDENTITY), ('template', template_matrix), ('same_image', same_matrix))}
        cases.append(dict(episode=episode, reference=reference, variant=name, template=template, same_image=same,
                          template_transform=template_matrix.tolist(), same_image_transform=same_matrix.tolist(),
                          mean_mapping_error=mapping_error, predictions=estimates))
    return cases


def summarize(rows):
    groups = {'clean': [row for row in rows if row['variant'] == 'clean'],
              'synthetic': [row for row in rows if row['variant'] != 'clean']}
    groups.update({name: [row for row in rows if row['variant'] == name] for name in MOTIONS})
    assert len(groups['clean']) == 20 and len(groups['synthetic']) == 60
    summary = {}
    for name, group in groups.items():
        error = {key: float(np.mean([row['error_cm'][key] for row in group])) for key in group[0]['error_cm']}
        mapping = {key: float(np.mean([row['mean_mapping_error'][key] for row in group]))
                   for key in group[0]['mean_mapping_error']}
        summary[name] = dict(cases=len(group), mean_error_cm=error, mean_mapping_error=mapping,
                             template_improved=sum(row['error_cm']['template'] < row['error_cm']['raw'] for row in group),
                             template_intervened=sum(row['template']['applied'] for row in group),
                             same_image_intervened=sum(row['same_image']['applied'] for row in group))
    clean, synthetic = summary['clean'], summary['synthetic']
    passed = (synthetic['mean_error_cm']['raw'] - synthetic['mean_error_cm']['template']
              >= GATE['synthetic_mean_cm_improvement_min']
              and synthetic['template_improved'] >= GATE['synthetic_improved_cases_min']
              and clean['mean_error_cm']['template'] - clean['mean_error_cm']['raw'] <= GATE['clean_mean_cm_loss_max']
              and clean['template_intervened'] <= GATE['clean_interventions_max'])
    return summary, passed


def run():
    import torch
    from v499_authorized_ice_evaluation.dispatch import live_allocation

    lock, original = source.read(LOCK), source.read(source.LOCK)
    verify(lock)
    verify(original)
    assert lock['motions'] == MOTIONS and lock['gate'] == GATE
    allocation = live_allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(1)
    fixture()
    describe = make_encoder()
    raw = source.read(source.RAW)['tasks']
    calibration = source.read(source.CALIBRATION)['camera_calibration']
    models = source.read(source.FITTED / 'models.json')
    baseline = source.read(source.FITTED / 'validation_predictions.json')
    output = HERE / f"GPU_{allocation['JobId']}"
    output.mkdir()
    rows = []
    for task, cohort in lock['cohorts'].items():
        frames = load_frames(raw[task], cohort)
        instruction = original['tasks'][task]['instruction']
        cameras, model = calibration[instruction]['geometry'], models[task]

        def task_describe(exterior, wrist, pose):
            return describe(exterior, wrist, pose, instruction)

        templates = {episode: task_describe(*frames[episode])[0] for episode in cohort['references']}
        predictions = [row for episode in cohort['probes']
                       for row in predict_probe(episode, frames[episode], task_describe, templates, model,
                                                cameras, baseline[str(episode)])]
        labels = source.read(source.BANK / f'task_{task}' / 'validation_labels.json')
        movable = [not item['fixed'] for item in model]
        for row in predictions:
            truth = np.asarray(labels[str(row['episode'])])[movable]
            row['error_cm'] = {arm: float(100 * np.linalg.norm(np.asarray(xyz)[movable] - truth, axis=1).mean())
                               for arm, xyz in row['predictions'].items()}
            row['task'] = int(task)
        rows.extend(predictions)
        print('verified clean probes and three known image-plane motions', task, len(predictions), flush=True)
    summary, passed = summarize(rows)
    source.write(output / 'cases.json', rows)
    with (output / 'case_errors.csv').open('x') as handle:
        writer = csv.writer(handle)
        writer.writerow(('task', 'episode', 'variant', 'clean_train_reference', 'template_intervened',
                         'raw_cm', 'template_cm', 'same_image_cm', 'known_inverse_cm'))
        for row in rows:
            writer.writerow([row[key] for key in ('task', 'episode', 'variant', 'reference')]
                            + [row['template']['applied'], *row['error_cm'].values()])
    source.write(output / 'verified.json', dict(lock=source.sha(LOCK), job=allocation['JobId'], summary=summary,
                 qualifies_for_clean_policy_check=passed, clean_train_references=80, clean_validation_episodes=20,
                 plus_inputs=0, new_optimizer_updates=0, new_policy_rollouts=0,
                 sources={str(path): source.sha(path) for path in output.iterdir()}))
    print('completed canonicalization screen', passed, summary, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[cli.parse_args().mode]()
