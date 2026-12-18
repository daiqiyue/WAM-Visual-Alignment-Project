"""Recover original-clean two-finger grasp targets at the planned approach frame."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

import numpy as np

from v318_original_grasp_events import labels as clean

from ..background_carry_correction.early_visual import RetryRangeFile
from ..camera_geometry_gate.qualify import read, sha, write
from ..layout_support_diagnostic import closure_timing as timing
from ..lift_alignment.contact_geometry import finger_contacts
from .control import limits
from .physical import center


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'pinch_labels_lock.json'


def select(episode):
    if not episode['labels']:
        return None
    step = min(label['contact_step'] for label in episode['labels'])
    first = {label['target'] for label in episode['labels'] if label['contact_step'] == step}
    if len(first) != 1:
        return None
    return step, next(iter(first))


def freeze():
    sources = (Path(__file__), HERE / 'pinch_protocol.md', HERE / 'PINCH_LABELS.sbatch', clean.PLAN,
               Path(clean.__file__), clean.BASE / 'verified.json', HERE / 'control.py', HERE / 'physical.py',
               HERE.parent / 'lift_alignment/contact_geometry.py')
    proof = read(clean.BASE / 'verified.json')
    plan = clean.checked()
    assert plan['original_clean_only'] and proof['original_clean_only'] and proof['no_policy_updates']
    digests = {str(p): sha(p) for p in sources}
    by_task = {}
    for task, spec in sorted(plan['tasks'].items()):
        assert 'libero_10' in spec['url'].lower() and 'libero-plus' not in spec['url'].lower()
        path, = clean.BASE.glob(f'CPU_*_t{task}/completed.json')
        assert sha(path) == proof['sources'][str(path)]
        digests[str(path)] = sha(path)
        result = read(path)['rows']
        assert [(r['episode'], r['raw_demo'], r['split']) for r in result] == [
            (r['episode'], r['raw_demo'], r['split']) for r in spec['records']]
        by_task[task] = str(path)
    write(LOCK, dict(sources=digests, task_contact_records=by_task, plus_training_inputs=0,
                     goal='First three stable contact frames of original clean grasps',
                     reference='Per-task role-average local surface pair, privileged body transform'))


def restored(env, demo, frame, limit):
    from robosuite.utils.transform_utils import quat2axisangle

    obs = env.set_init_state(demo['states'][frame + 1])
    sensed = np.r_[obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat'].copy()), obs['robot0_gripper_qpos']]
    saved = np.r_[demo['obs/ee_states'][frame], demo['obs/gripper_states'][frame]]
    return clean.qualified(sensed, saved, limit)


def extract(env, archive, spec, episode, task):
    identity = {field: episode[field] for field in ('episode', 'split', 'raw_demo')}
    result = dict(identity, task=task)
    contact = select(episode)
    if contact is None:
        return dict(result, reason='absent_or_ambiguous_first_movable_grasp')
    frame, target = contact
    demo = archive['data'][episode['raw_demo']]
    actions = demo['actions'][1:, 6]
    segment = timing.closing_span(actions, frame)
    if segment is None:
        return dict(result, reason='no_compatible_close_segment')
    close, reopen = segment
    early, _ = limits(close, frame, reopen)
    xml = demo.attrs['model_file']
    xml = xml.decode() if isinstance(xml, bytes) else xml
    env.reset_from_xml_string(clean.probe.relocated(xml, (clean.probe.mine.VENDOR / 'libero/libero').resolve()))
    if not restored(env, demo, early, spec['limits']):
        return dict(result, reason='unregistered_approach')
    origin, orientation = center(env, target)
    samples = []
    for step in range(frame, frame + 3):
        if not restored(env, demo, step, spec['limits']):
            return dict(result, reason='unregistered_contact')
        samples.append(finger_contacts(env, step, target))
    local = np.median(np.array([[np.mean([p['point_m'] for p in side], axis=0)
                                  for side in snap['contacts']] for snap in samples]), axis=0)
    world = origin + orientation.apply(local)
    return dict(result, role=target, frame=early, contact=frame, close=close, reopen=reopen,
                points_local_m=local.tolist(), points_world_m=world.tolist(),
                object_position_m=origin.tolist(), object_rotation_xyzw=orientation.as_quat().tolist(),
                separation_m=float(np.linalg.norm(local[1] - local[0])),
                best_opposing_normal_dot=float(np.median([s['opposition_min_dot'] for s in samples])))


def run(root, task):
    import h5py
    from simulator_logging import prepare_simulator_logging

    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('MUJOCO_GL') == 'disable'
    lock = read(LOCK)
    assert all(sha(Path(p)) == h for p, h in lock['sources'].items())
    task = int(task)
    spec = clean.checked()['tasks'][str(task)]
    raw = read(Path(lock['task_contact_records'][str(task)]))['rows']
    out = root / f'task_{task}'
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0, str(clean.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(clean.ROOT / 'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv

    assert Path(sys.modules[ControlEnv.__module__].__file__).resolve().is_relative_to(clean.probe.mine.VENDOR)
    env = ControlEnv(spec['bddl'], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    env.seed(0)
    env.reset()
    rows = []
    try:
        with RetryRangeFile(spec['url'], byte_limit=160 * 1024**2) as stream, h5py.File(stream, 'r') as archive:
            for episode in raw:
                row = extract(env, archive, spec, episode, task)
                rows.append(row)
                print('Clean contact-pair target', task, episode['episode'], row.get('reason', 'registered'), flush=True)
            used = stream.downloaded
    finally:
        env.close()
    write(out / 'completed.json', dict(lock=sha(LOCK), task=task, plus_training_inputs=0, downloaded_bytes=used, rows=rows))


def evaluate(root):
    from scipy.spatial.transform import Rotation

    paths = sorted(root.glob('task_*/completed.json'))
    parts = [read(p) for p in paths]
    assert len(parts) == 10 and {r['task'] for r in parts} == set(range(10))
    assert all(p['lock'] == sha(LOCK) and p['plus_training_inputs'] == 0 for p in parts)
    rows = [row for part in parts for row in part['rows']]
    assert len(rows) == len({r['episode'] for r in rows}) == 379
    assert Counter(r['split'] for r in rows) == {'train': 308, 'validation': 71}
    usable = [row for row in rows if 'points_local_m' in row]
    groups = defaultdict(list)
    for row in usable:
        if row['split'] == 'train':
            groups[(row['task'], row['role'])].append(row['points_local_m'])
    templates = {key: np.mean(points, axis=0) for key, points in groups.items()}
    errors = []
    for r in usable:
        if r['split'] == 'train':
            continue
        group = (r['task'], r['role'])
        if group not in templates:
            continue
        guessed = templates[group]
        true = np.asarray(r['points_local_m'])
        delta_a = guessed[1] - guessed[0]
        delta_b = true[1] - true[0]
        if min(np.linalg.norm(delta_a), np.linalg.norm(delta_b)) < 1e-8:
            continue
        direction = float(np.degrees(np.arccos(np.clip((delta_a @ delta_b) /
                          (np.linalg.norm(delta_a) * np.linalg.norm(delta_b)), -1, 1))))
        transform = Rotation.from_quat(r['object_rotation_xyzw'])
        reconstructed = np.asarray(r['object_position_m']) + transform.apply(true)
        np.testing.assert_allclose(reconstructed, r['points_world_m'], atol=1e-12)
        errors.append(dict(task=r['task'], episode=r['episode'], role=r['role'], axis_error_deg=direction,
                           endpoint_mae_m=float(np.linalg.norm(true - guessed, axis=1).mean()),
                           centroid_error_m=float(np.linalg.norm(true.mean(0) - guessed.mean(0)))))
    summary = {part: dict(total=sum(r['split'] == part for r in rows),
                          usable=sum(r['split'] == part for r in usable),
                          excluded=dict(Counter(r['reason'] for r in rows if r['split'] == part and 'reason' in r)))
               for part in ('train', 'validation')}
    scores = {key: float(np.mean([row[key] for row in errors]))
              for key in ('axis_error_deg', 'endpoint_mae_m', 'centroid_error_m')}
    write(root / 'verified.json', dict(lock=sha(LOCK), sources={str(p): sha(p) for p in paths},
           summary=summary, training_groups=len(groups), template_validation=errors, error_means=scores,
           plus_training_inputs=0, policy_rollouts=0))
    print('Clean approach labels', summary, 'mean heldout contact-pair template errors', scores, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'evaluate'))
    parser.add_argument('--root', type=Path)
    parser.add_argument('--task', type=int)
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze()
    elif args.mode == 'run':
        run(args.root, args.task)
    else:
        evaluate(args.root)
