"""Evaluate a single initial flange estimate through the existing action interface."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.placement_pose_retrieval import live as reference
from . import sweep, visual
from .geometry import Gripper


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'translation_control_lock.json'
RUNS = HERE / 'translation_runs'
SOURCE = HERE / 'visual_GPU_7589596'
LIMIT = 16.


def corrected_coordinates(uv, visible, camera, delta):
    if camera != 'external' or not np.any(delta):
        return uv, visible
    shifted = uv + delta / 128.
    return shifted, visible & (shifted >= 0.).all(axis=1) & (shifted < 1.).all(axis=1)


def fixture():
    uv = np.array([[.5, .5], [.99, .5]])
    valid = np.ones(2, dtype=bool)
    shift = np.array([4., -2.])
    value, eligible = corrected_coordinates(uv, valid, 'external', shift)
    np.testing.assert_allclose(value, uv + shift / 128.)
    assert eligible.tolist() == [True, False]
    assert corrected_coordinates(uv, valid, 'wrist', shift)[0] is uv
    assert corrected_coordinates(uv, valid, 'external', np.zeros(2))[0] is uv


def freeze():
    fixture()
    visual_result = read(SOURCE / 'verified.json')
    assert not visual_result['gate_passed'] and visual_result['checkpoint'] == sha(SOURCE / 'head.npz')
    flange = read(SOURCE / 'flange_translation_readback.json')
    assert flange['readout'] == sha(SOURCE / 'verified.json') and flange['new_rollouts'] == 0
    threshold = flange['thresholds_px_on_same_clean_split']['0']
    old = read(reference.LOCK)
    scored = read(reference.PRIOR / 'independent_control.json')
    assert scored['lock'] == sha(Path(old['prior_lock'])) and set(old['refs']) == {case['case'] for case in scored['rows']}
    groups = {stage: [sorted(case['case'] for case in scored['rows'] if case['category'] == category and case['task'] // 2 == pair)
                     for pair in range(5)] for stage, category in (('clean', 'Clean'), ('viewpoint', 'Camera Viewpoints'))}
    assert [len(group) for group in groups['clean']] == [4] * 5
    assert [len(group) for group in groups['viewpoint']] == [8] * 5
    paths = (Path(__file__), HERE / 'translation_control_protocol.md', HERE / 'TRANSLATION.sbatch',
             visual.LOCK, SOURCE / 'verified.json', SOURCE / 'flange_translation_readback.json', SOURCE / 'head.npz',
             reference.LOCK, sweep.GRIPPER_XML, Path(reference.__file__), reference.PRIOR / 'independent_control.json')
    write(LOCK, dict(sources={str(path): sha(path) for path in paths}, groups=groups, threshold_px=threshold, limit_px=LIMIT,
                     max_clean_regressions=1, checkpoint=old['checkpoint'], seed=7,
                     clean_cases=20, exposed_development_viewpoints=40, plus_training_inputs=0))
    print('Locked one-observation clean gate and exposed viewpoint followup', sha(LOCK), flush=True)


class Shift:
    def __init__(self, policy, inputs):
        import torch
        self.policy = policy
        self.threshold = inputs['threshold_px']
        self.model = Gripper(sweep.GRIPPER_XML)
        self.decision = None
        self.offset = np.zeros(2)
        with np.load(SOURCE / 'head.npz', allow_pickle=False) as model:
            self.weights = torch.as_tensor(model['weights'][:, 1:2].copy(), device='cuda')
            self.projection = torch.as_tensor(model['projection'].copy(), device='cuda')

    def locate(self, model, current):
        assert self.decision is None and self.policy.ext.teacher is model
        camera = self.policy.cal[current.instruction]['geometry']['external']
        point = self.model.world_points(current.proprio)[1:2]
        expected, depth = sweep.project(camera, point, sweep.CHANGES['identity'])
        expected = 128. - expected
        image_feature = visual.features(model, self.projection, [current.image])
        score = (image_feature @ self.weights)[0].T.cpu().numpy()
        predicted = visual.decoded(score)
        available = bool(sweep.in_frame(expected, depth)[0] and sweep.in_frame(predicted, depth)[0])
        delta = (predicted - expected)[0]
        radius = float(np.linalg.norm(delta))
        enabled = available and radius > self.threshold
        self.offset = delta * min(1., LIMIT / radius) if enabled else np.zeros(2)
        self.decision = dict(applied=enabled, expected_px=expected[0].tolist(), predicted_px=predicted[0].tolist(),
                             radius_px=radius, used_px=self.offset.tolist(), location_available=available)


def checked_inputs(stage):
    selection = read(LOCK)
    assert all(sha(Path(path)) == digest for path, digest in selection['sources'].items())
    if stage == 'viewpoint':
        clean = read(HERE / 'translation_clean.json')
        assert clean['lock'] == sha(LOCK) and clean['passed_clean'] and len(clean['rows']) == selection['clean_cases']
    return selection, reference.get_cases()


def receipt(camera, stage, case, witness):
    matches = list(RUNS.glob(f"GPU_*/{stage}/{case['case_id']}/retrieval/verified.json"))
    if not matches:
        return None
    path, = matches
    result = camera.runner.checked_arm(path, case, sha(LOCK))
    assert result['variant'] == 'flange_translation' and result['first'] == witness
    return result


def run(stage, slots):
    import torch
    from research_week_20261204.camera_geometry_gate import camera_closedloop as camera
    from research_week_20261204.scene_visual import vision

    lock, (old, cases, witnesses) = checked_inputs(stage)
    _, _, _, _, plan = camera.inputs()
    assert lock['checkpoint'] == plan['checkpoint']
    assert len(set(slots)) == len(slots) and slots
    selection = [key for slot in slots for key in lock['groups'][stage][slot]]
    allocation = camera.runner.old.live_allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    RUNS.mkdir(exist_ok=True)
    output = RUNS / f"GPU_{allocation['JobId']}"
    output.mkdir()
    count = 0
    with torch.no_grad(), camera.policy_for(plan, camera.read(camera.LOCK)['threshold']) as policy:
        correct = Shift(policy, lock)
        original_grid = camera.runner.old.teacher_grid
        original_projection = vision.project

        def grid(model, current, projection):
            correct.locate(model, current)
            return original_grid(model, current, projection)

        def project(points, pose, calibration, view):
            uv, visible = original_projection(points, pose, calibration, view)
            return corrected_coordinates(uv, visible, view, correct.offset)

        with camera.runner.renderer(output / 'renderer', policy.ext.rt.mode) as (process, pipe):
            for key in selection:
                case, witness = cases[key], witnesses[key]
                if receipt(camera, stage, case, witness) is not None:
                    continue
                baseline = {arm: camera.runner.checked_arm(Path(path), case, sha(Path(old['prior_lock'])))
                            for arm, path in old['refs'][key].items()}
                assert all(record['first'] == witness for record in baseline.values())
                pipe.send(('qualify', case, witness))
                assert pipe.poll(180), 'Repeated camera reset timed out before actions'
                status, evidence = pipe.recv()
                assert status == 'qualified', evidence
                first = evidence['first']
                assert first == evidence['second'] == witness
                target = output / stage / key / 'retrieval'
                target.mkdir(parents=True)
                write(target.parent / 'qualified_start.json', evidence)
                policy.case, policy.dest, policy.arm_under_test = case, target, 'retrieval'
                policy.first_native = baseline['native']['first_packet']
                policy.expected_start = dict(observation={name: first[name] for name in camera.runner.OBSERVATION},
                                             physics=case['CPU_warm_physics_sha256'], raw=case['raw_float64_sha256'])
                correct.decision = None
                with patch.object(camera.runner.old, 'teacher_grid', grid), patch.object(vision, 'project', project):
                    result = camera.runner.old.run_trial(policy, process, pipe, dict(case=case, first=first), target)
                assert correct.decision is not None
                assets = {name: sha(target / name) for name in camera.runner.ARTIFACTS}
                if not correct.decision['applied']:
                    assert assets['actions.npy'] == baseline['retrieval']['assets']['actions.npy']
                record = dict(execution=sha(LOCK), case=key, arm='retrieval', variant='flange_translation',
                              job=allocation['JobId'], first=first, choice=policy.choice, steps=result['steps'],
                              success=result['success'], decision=correct.decision, reason=result['termination_reason'],
                              assets=assets, first_packet=camera.runner.packet_trace(target / 'action_trace.jsonl', result['steps']))
                write(target / 'verified.json', record)
                assert receipt(camera, stage, case, witness) is not None
                count += 1
                print('flange translation', stage, key, record['success'], record['decision'], flush=True)
    write(output / 'completed.json', dict(lock=sha(LOCK), stage=stage, slots=slots, scored_rollouts=count))


def report(stage):
    from research_week_20261204.camera_geometry_gate import camera_closedloop as camera

    lock, (old, cases, witnesses) = checked_inputs(stage)
    out = []
    for key in (key for group in lock['groups'][stage] for key in group):
        case = cases[key]
        match = {arm: camera.runner.checked_arm(Path(path), case, sha(Path(old['prior_lock'])))
                 for arm, path in old['refs'][key].items()}
        candidate = receipt(camera, stage, case, witnesses[key])
        assert candidate is not None and all(row['first'] == candidate['first'] == witnesses[key] for row in match.values())
        if not candidate['decision']['applied']:
            assert candidate['assets']['actions.npy'] == match['retrieval']['assets']['actions.npy']
        out.append(dict(case=key, task=case['task_index'], decision=candidate['decision'], success=int(candidate['success']),
                        **{arm: int(row['success']) for arm, row in match.items()}, receipt=candidate['receipt']))
    passes = stage == 'clean' and sum(row['retrieval'] > row['success'] for row in out) <= lock['max_clean_regressions']
    write(HERE / f'translation_{stage}.json', dict(lock=sha(LOCK), rows=out, passed_clean=passes, new_rollouts=len(out),
                                                  applied=sum(row['decision']['applied'] for row in out),
                                                  successes={key: sum(row[key] for row in out) for key in ('native', 'retrieval', 'success')},
                                                  paired={arm: camera.compare(out, arm) for arm in ('native', 'retrieval')},
                                                  plus_training_inputs=0))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'report'))
    parser.add_argument('stage', choices=('clean', 'viewpoint'), nargs='?')
    parser.add_argument('slots', type=int, nargs='*')
    a = parser.parse_args()
    {'freeze': freeze, 'run': lambda: run(a.stage, a.slots), 'report': lambda: report(a.stage)}[a.mode]()
