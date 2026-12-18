"""Freeze, encode and evaluate original clean reference registration."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research_week_20261204.camera_geometry_gate import qualify as base
from research_week_20261204.camera_geometry_gate.canonical_view import geometry as previous_geometry, screen as previous_screen
from research_week_20261204.kinematic_camera_calibration import sweep, translation_control as translation, visual
from research_week_20261204.kinematic_camera_calibration.geometry import Gripper
from research_week_20261204.scene_visual import vision

from . import matching


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'screen_lock.json'
MOTIONS = previous_screen.MOTIONS
MODES = ('fixed', 'flange_translation', 'scene_only', 'scene_flange')
GATE = dict(min_gain_cm=.10, min_improved=75, max_clean_loss_cm=.10, max_clean_triggers=10)


def freeze():
    matching.fixtures()
    plan = base.read(base.LOCK)
    previous_screen.verify(plan)
    landmark = base.read(translation.SOURCE / 'verified.json')
    assert landmark['plus_training_inputs'] == 0 and landmark['checkpoint'] == base.sha(translation.SOURCE / 'head.npz')
    prior = base.read(translation.LOCK)
    assert prior['plus_training_inputs'] == 0
    assert plan['original_clean_only'] and plan['plus_rows'] == 0
    cohorts = {task: dict(references=row['train'][:8], probes=row['validation']) for task, row in plan['tasks'].items()}
    reference_ids = {i for row in cohorts.values() for i in row['references']}
    validation_ids = {i for row in cohorts.values() for i in row['probes']}
    assert len(reference_ids) == 80 and len(validation_ids) == 70 and not reference_ids & validation_ids
    paths = (HERE / 'protocol.md', HERE / 'SCREEN.sbatch', Path(__file__), Path(matching.__file__), base.LOCK,
             Path(previous_screen.__file__), Path(previous_geometry.__file__), translation.LOCK,
             translation.SOURCE / 'head.npz', translation.SOURCE / 'verified.json', visual.LOCK,
             Path(visual.__file__), sweep.GRIPPER_XML, Path(sweep.__file__), Path(vision.__file__))
    base.write(LOCK, dict(sources=dict(plan['sources'], **{str(p): base.sha(p) for p in paths}), cohorts=cohorts,
                          gate=GATE, validation_only_motions=MOTIONS, modes=list(MODES), original_clean_references=80,
                          original_clean_probes=70, transformed_probes=210, plus_inputs=0,
                          new_optimizer_updates=0, planned_policy_rollouts=0))
    print('Locked 80 original clean reference frames and 70 isolated validation episodes', base.sha(LOCK), flush=True)


class Registration:
    def __init__(self, model):
        import torch

        self.model = model
        self.kinematics = Gripper(sweep.GRIPPER_XML)
        with np.load(translation.SOURCE / 'head.npz', allow_pickle=False) as head:
            self.projection = torch.as_tensor(head['projection'].copy(), device='cuda')
            self.flange_head = torch.as_tensor(head['weights'][:, 1:2].copy(), device='cuda')
        self.translation_limit = base.read(translation.LOCK)['limit_px']
        self.translation_threshold = base.read(translation.LOCK)['threshold_px']

    def nominal_flange(self, pose, geometry):
        world = self.kinematics.world_points(pose)[1:2]
        projection, depth = sweep.project(geometry['external'], world, sweep.CHANGES['identity'])
        visible = sweep.in_frame(128. - projection, depth)[0]
        return 128. - projection[0], bool(visible)

    def describe(self, exterior, wrist):
        return visual.features(self.model, self.projection, [exterior, wrist])

    def estimate(self, exterior, wrist, pose, geometry, library, modes=MODES):
        descriptor = self.describe(exterior, wrist)
        scores = (descriptor[0] @ self.flange_head).T.cpu().numpy()
        observed = visual.decoded(scores)[0].astype(np.float64)
        nominal, visible = self.nominal_flange(pose, geometry)
        visible = visible and bool(np.all(observed >= 2.) and np.all(observed < 126.))
        desc = descriptor.cpu().numpy()
        ranked = sorted(library, key=lambda item: (-float(np.sum(item['wrist'] * desc[1])), item['episode']))[:3]
        source, target, confidence, origin = matching.match(desc[0], ranked, observed if visible else None)
        delta = observed - nominal
        distance = float(np.linalg.norm(delta))
        fits = {}
        if 'fixed' in modes:
            fits['fixed'] = matching.IDENTITY, dict(applied=False, reason='fixed')
        if 'flange_translation' in modes:
            applied = visible and distance > self.translation_threshold
            movement = delta * min(1., self.translation_limit / distance) if applied else np.zeros(2)
            fits['flange_translation'] = matching.matrix_from_similarity(1., complex(*movement)), dict(applied=applied)
        if 'scene_only' in modes:
            fits['scene_only'] = matching.fit(source, target, confidence)
        if 'scene_flange' in modes:
            if visible:
                fits['scene_flange'] = matching.fit(source, target, confidence, flange=(nominal, observed))
            else:
                fits['scene_flange'] = matching.IDENTITY, dict(applied=False, reason='flange_unavailable', matches=len(source))
        evidence = dict(references=[item['episode'] for item in ranked], nominal_flange_px=nominal.tolist(),
                        observed_flange_px=observed.tolist(), flange_available=visible, flange_motion_px=distance,
                        represented_references=len(set(origin.tolist())))
        return fits, evidence


def read_bank(path, task):
    with np.load(path, allow_pickle=False) as saved:
        ids, descriptors, flange = [saved[f'{name}_{task}'] for name in ('ids', 'descriptors', 'flange')]
        assert len(ids) == 8 and descriptors.shape == (8, 2, 1024, 128) and flange.shape == (8, 2)
        return [dict(episode=int(episode), external=pair[0].astype(np.float32), wrist=pair[1].astype(np.float32), flange=point)
                for episode, pair, point in zip(ids, descriptors, flange, strict=True)]


def estimates_one_probe(registration, frame, instruction, library, model, geometry, teacher):
    from wrappers.models import CurrentObservation
    from v315_raw_camera_probe_recovery.extract import teacher_grid

    exterior, wrist, pose = frame
    source_project = vision.project
    for condition, motion in [('clean', np.eye(3)), *MOTIONS.items()]:
        image = exterior if condition == 'clean' else previous_geometry.warp_rgb(exterior, np.asarray(motion))
        fits, detail = registration.estimate(image, wrist, pose, geometry, library)
        grid = (teacher_grid(registration.model, CurrentObservation(image, wrist, pose, instruction), teacher[0]) @ teacher[1])
        grid = grid.reshape(2, 14, 14, 32).cpu().numpy()
        predictions, mapping, evidence = {}, {}, {}
        target = previous_geometry.map_points(matching.INTERIOR / 128., np.asarray(motion)) * 128.
        for arm, (matrix, status) in fits.items():
            def project(points, wrist_pose, cameras, view):
                uv, seen = source_project(points, wrist_pose, cameras, view)
                return matching.coordinates(uv, seen, view, matrix)

            with patch.object(vision, 'project', project):
                predictions[arm] = vision.estimate(grid, pose, geometry, model, 'dino')
            mapping[arm] = float(np.linalg.norm(matching.transform(matching.INTERIOR, matrix) - target, axis=1).mean())
            evidence[arm] = dict(status, matrix=matrix.tolist())
        yield condition, predictions, mapping, dict(detail, fits=evidence)


def summarize(rows):
    groups = dict(clean=[r for r in rows if r['condition'] == 'clean'],
                  transformed=[r for r in rows if r['condition'] != 'clean'])
    groups.update({name: [r for r in rows if r['condition'] == name] for name in MOTIONS})
    assert len(groups['clean']) == 70 and len(groups['transformed']) == 210
    summary = {}
    for key, group in groups.items():
        scores = {}
        for arm in MODES:
            scores[arm] = dict(mean_error_cm=float(np.mean([r['world_cm'][arm] for r in group])),
                               median_mapping_px=float(np.median([r['mapping_px'][arm] for r in group])),
                               interventions=sum(r['evidence']['fits'][arm]['applied'] for r in group),
                               improved=sum(r['world_cm'][arm] < r['world_cm']['fixed'] for r in group))
        summary[key] = dict(cases=len(group), **scores)
    clean, perturbed = (summary[key] for key in ('clean', 'transformed'))
    passed = (perturbed['fixed']['mean_error_cm'] - perturbed['scene_flange']['mean_error_cm'] >= GATE['min_gain_cm']
              and perturbed['scene_flange']['improved'] >= GATE['min_improved']
              and clean['scene_flange']['mean_error_cm'] - clean['fixed']['mean_error_cm'] <= GATE['max_clean_loss_cm']
              and clean['scene_flange']['interventions'] <= GATE['max_clean_triggers'])
    return summary, passed


def run():
    import torch
    from transformers import Dinov2WithRegistersModel
    from v499_authorized_ice_evaluation.dispatch import live_allocation

    matching.fixtures()
    lock = base.read(LOCK)
    previous_screen.verify(lock)
    assert lock['gate'] == GATE and lock['validation_only_motions'] == MOTIONS and lock['plus_inputs'] == 0
    allocation = live_allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    model, loading = Dinov2WithRegistersModel.from_pretrained(str(base.DINO), local_files_only=True, output_loading_info=True)
    assert not any(loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'))
    registration = Registration(model.cuda().eval().requires_grad_(False))
    teacher = (torch.randn((768, 64), generator=torch.Generator().manual_seed(24601)).cuda() / 8,
               torch.randn((64, 32), generator=torch.Generator().manual_seed(26502)).cuda() / 32**.5)
    calibration = base.read(base.CALIBRATION)['camera_calibration']
    models = base.read(base.FITTED / 'models.json')
    raw = base.read(base.RAW)['tasks']
    original = base.read(base.LOCK)
    output = HERE / f"GPU_{allocation['JobId']}"
    output.mkdir()
    bank, rows = {}, []
    with torch.inference_mode():
        for task, cohort in lock['cohorts'].items():
            frames = previous_screen.load_frames(raw[task], cohort)
            name = original['tasks'][task]['instruction']
            geometry, geometry_model = calibration[name]['geometry'], models[task]
            descriptors, flange = [], []
            for eid in cohort['references']:
                exterior, wrist, pose = frames[eid]
                descriptors.append(registration.describe(exterior, wrist).cpu().numpy().astype(np.float16))
                flange.append(registration.nominal_flange(pose, geometry)[0])
            bank[f'ids_{task}'] = np.asarray(cohort['references'])
            bank[f'descriptors_{task}'] = np.asarray(descriptors)
            bank[f'flange_{task}'] = np.asarray(flange)
            library = [dict(episode=eid, external=pair[0].astype(np.float32), wrist=pair[1].astype(np.float32), flange=position)
                       for eid, pair, position in zip(cohort['references'], descriptors, flange, strict=True)]
            labels = base.read(base.BANK / f'task_{task}' / 'validation_labels.json')
            movable = [not item['fixed'] for item in geometry_model]
            for episode in cohort['probes']:
                truth = np.asarray(labels[str(episode)])[movable]
                for condition, predictions, mapped, evidence in estimates_one_probe(registration, frames[episode], name,
                                                                                   library, geometry_model, geometry, teacher):
                    error = {arm: float(np.linalg.norm(xyz[movable] - truth, axis=1).mean() * 100)
                             for arm, xyz in predictions.items()}
                    rows.append(dict(task=int(task), episode=episode, condition=condition, world_cm=error,
                                     mapping_px=mapped, evidence=evidence))
            print('Measured original clean and virtual validation probes for task', task, 'total', len(rows), flush=True)
    bank_path = output / 'train_reference_descriptors.npz'
    np.savez_compressed(bank_path, **bank)
    cases = output / 'cases.json'
    base.write(cases, rows)
    summary, passed = summarize(rows)
    base.write(output / 'verified.json', dict(lock=base.sha(LOCK), job=allocation['JobId'], summary=summary,
                                             passed_for_clean_policy_check=passed, assets={str(p): base.sha(p) for p in (bank_path, cases)},
                                             reference_training_episodes=80, validation_episodes=70, plus_inputs=0,
                                             new_policy_rollouts=0, new_optimizer_updates=0))
    print('Completed spatial camera screen', passed, summary, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[parser.parse_args().mode]()
