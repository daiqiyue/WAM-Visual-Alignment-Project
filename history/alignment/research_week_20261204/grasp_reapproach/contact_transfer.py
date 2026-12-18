"""Test clean-trained visual contact readouts at fixed development alarm instants."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import traceback

import numpy as np

from ..background_carry_correction.early_visual import visual_features
from ..camera_geometry_gate.qualify import ALIGN, read, sha, write
from ..clean_appearance_router import certified_replica_renderer as replica
from ..heldout_reporting import grasp_alignment_readout as transfer
from . import alarm_physics


HERE = alarm_physics.HERE
LOCK = HERE/'contact_transfer_lock.json'
CLEAN_HEADS = transfer.HERE/'grasp_alignment_readout_CPU_7599723/heads.json'
CLEAN_PROOF = CLEAN_HEADS.with_name('verified.json')
PHYSICS = HERE/'alarm_physics_verified.json'


def freeze():
    source = read(PHYSICS)
    diagnostic = alarm_physics.checked()
    assert source['lock'] == sha(alarm_physics.LOCK)
    assert all(sha(Path(p)) == h for p, h in source['sources'].items())
    fit = read(CLEAN_PROOF)
    assert fit['heads_sha'] == sha(CLEAN_HEADS) and fit['plus_training_inputs'] == 0
    assert fit['lock'] == sha(transfer.EXECUTION) and fit['train_rows'] == 700 and fit['validation_rows'] == 153
    assert all(sha(Path(p)) == h for p, h in fit['input_proofs'].items())
    roles = {tuple(r) for r in read(CLEAN_HEADS)['roles']}
    files = {Path(__file__), HERE/'CONTACT_TRANSFER_GPU.sbatch', HERE/'CONTACT_TRANSFER_REPORT.sbatch',
             HERE/'contact_transfer.md', alarm_physics.LOCK, PHYSICS, CLEAN_HEADS, CLEAN_PROOF,
             transfer.EXECUTION, Path(transfer.__file__), Path(visual_features.__code__.co_filename),
             replica.CERTIFICATE, ALIGN/'expanded_plus/environment.py',
             ALIGN/'research_week_20261204/grasp_offset_transfer/visual_fit.py'}
    cases, unsupported = {}, {}
    for r in source['rows']:
        alarm = r['first_carry_alarm']
        if not alarm:
            continue
        cid, task, role = r['case'], r['task'], alarm['contact']['role']
        if (task, role) not in roles:
            unsupported[cid] = dict(task=task, role=role)
            continue
        item = diagnostic['cases'][cid]
        tick = alarm['tick']
        assert item['carry_alarm']['tick'] == tick and tick >= 32 and item['task'] == task
        files.update(Path(p) for p in item['paths'].values())
        cases[cid] = dict(case=item['case'], paths=item['paths'], task=task, role=role, tick=tick)
    assert len(cases)+len(unsupported) == 59
    cohort = sorted(cases)
    smoke = cohort[:1]
    rest = cohort[1:]
    groups = [smoke, *[rest[i::7] for i in range(7)]]
    write(LOCK, dict(sources={str(p): sha(p) for p in sorted(files)}, groups=groups, cases=cases,
                     unsupported=unsupported, heads_sha=sha(CLEAN_HEADS), threshold=0.5,
                     plus_training_inputs=0, model_updates=0, new_policy_rollouts=0))
    print('Frozen visual contact transfer', list(map(len, groups)), 'unsupported', len(unsupported), flush=True)


def checked():
    plan = read(LOCK)
    assert plan['threshold'] == .5 and plan['model_updates'] == plan['plus_training_inputs'] == plan['new_policy_rollouts'] == 0
    assert all(sha(Path(p)) == h for p, h in plan['sources'].items())
    return plan


def predict(task, role, causal, visual, heads):
    assert causal.shape == (136,) and visual.shape == (462,)
    key = [task, role]
    assert key in heads['roles']
    visibility = np.r_[visual[224:231], visual[455:462]]
    appearance = np.r_[visual[:224], visual[231:455]]
    common = np.r_[[r == key for r in heads['roles']], causal, visibility]
    with_image = np.r_[common, appearance]
    return {name: float(transfer.predict(model, common if name == transfer.ARMS[0] else with_image))
            for name, model in heads['models'].items()}


def prefix_features(poses, actions):
    assert len(poses) == len(actions)+1 and actions.shape[1] == 7
    # The training reader expects equal lengths and never reads the action at the current pose.
    padded = np.vstack((actions, np.zeros((1, 7), dtype=actions.dtype)))
    return transfer.causal_features(np.asarray(poses), padded, len(actions))


def fixture():
    plan = checked()
    heads = read(CLEAN_HEADS)
    fit = read(CLEAN_PROOF)
    expected = {(r['episode'], r['frame'], r['target']): r for r in fit['validation_predictions']}
    folder = transfer.feature_root()
    seen = set()
    for task in range(10):
        path, receipt = folder/f'task_{task}.npz', folder/f'task_{task}.json'
        record = read(receipt)
        assert fit['input_proofs'][str(path)] == sha(path) and fit['input_proofs'][str(receipt)] == sha(receipt)
        with np.load(path, allow_pickle=False) as data:
            for i, r in enumerate(record['rows']):
                if r['split'] != 'validation':
                    continue
                key = r['episode'], r['frame'], r['target']
                common = data['proprio'][i]
                rgb = data['visual'][i]
                visual = np.r_[rgb[:224], common[136:143], rgb[224:], common[143:150]]
                proposal = predict(task, r['target'], common[:136], visual, heads)
                ref = expected[key]['held_probability']
                np.testing.assert_allclose([proposal[k] for k in ref], list(ref.values()), rtol=0, atol=1e-12)
                seen.add(key)
    assert seen == expected.keys() and plan['heads_sha'] == sha(CLEAN_HEADS)
    poses = np.arange(96, dtype=float).reshape(12, 8)
    actions = np.arange(84, dtype=float).reshape(12, 7)
    expected_prefix = transfer.causal_features(poses, actions, 11)
    np.testing.assert_array_equal(prefix_features(poses, actions[:-1]), expected_prefix)
    print('All 153 clean validation frames reproduce the three frozen outputs', flush=True)


def current_receipt(cid):
    found = list(HERE.glob(f'contact_transfer_GPU_*/{cid}.json'))
    if not found:
        return None
    path, = found
    record = read(path)
    assert record['lock'] == sha(LOCK) and record['case'] == cid
    return dict(record, receipt=str(path))


def run(slot):
    from PIL import Image
    from expanded_plus.environment import bind_renderer, current_observation, hash_array, initialized, signature
    from v125_plus_glass_replay.exact_glass import build_fast
    from v149_background_contact_replay.replay import Trace
    from ..grasp_offset_transfer.visual_fit import Vision, load_calibration, setup

    allocation = setup()
    plan = checked()
    out = HERE/f"contact_transfer_GPU_{allocation['JobId']}"
    out.mkdir()
    _, environment = bind_renderer(out)
    from libero.libero.envs import env_wrapper

    certificate = replica.load(replica.CERTIFICATE, sha(replica.CERTIFICATE))
    original_glass = env_wrapper.glass_blur
    fast = build_fast(certificate['library'], original_glass)

    def glass(image, severity=1):
        return (fast if 40+severity in certificate['glass_codes'] else original_glass)(image, severity)

    env_wrapper.glass_blur = glass
    heads, model, calibration = read(CLEAN_HEADS), Vision(), load_calibration()
    previous = {r['case']: r['first_carry_alarm'] for r in read(PHYSICS)['rows'] if r['first_carry_alarm']}
    errors = []
    for cid in plan['groups'][slot]:
        if current_receipt(cid):
            continue
        item = plan['cases'][cid]
        task, role, tick = (item[k] for k in ('task','role','tick'))
        spec, path = item['case'], item['paths']
        receipt = read(Path(path['receipt']))
        actions = np.load(path['actions'], allow_pickle=False)
        try:
            with initialized(environment, spec, 10) as (world, obs):
                first = signature(world, obs, spec)
                assert first == receipt['first'], [k for k in first if first[k] != receipt['first'][k]]
                np.testing.assert_array_equal(world.get_sim_state(), np.load(path['initial'], allow_pickle=False))
                trace = Trace(world)
                trace.record(world, None)
                poses = [current_observation(obs)[2]]
                for action in actions[:tick]:
                    obs, _, done, _ = world.step(action.tolist())
                    assert not (done or world.check_success())
                    poses.append(current_observation(obs)[2])
                    trace.record(world, bool(action[6] > 0))
                image, wrist, pose = current_observation(obs)
            aperture = max(p[6]-p[7] for p in (poses[-9], poses[-1]))
            assert float(aperture) == previous[cid]['aperture_m'], ('aperture', float(aperture), previous[cid]['aperture_m'])
            column = trace.names.index(trace.subject_bodies[role])
            recent = np.array([r[1][column] == 3 for r in trace.samples[-8:]])
            assert bool(recent.any()) == previous[cid]['contact']['recent_bilateral_contact'], ('contact', recent.tolist())
            views = [np.asarray(Image.fromarray(rgb).resize((128,128),Image.Resampling.BOX)) for rgb in (image, wrist)]
            causal = prefix_features(poses, actions[:tick])
            descriptor = visual_features(model.grid(views), pose, np.zeros(3), calibration[task])
            probabilities = predict(task, role, causal, descriptor, heads)
            physical_label = 'held' if recent[-3:].all() else ('uncertain' if recent.any() else 'unheld')
            write(out/f'{cid}.json', dict(lock=sha(LOCK), case=cid, tick=tick, category=spec['category'], role=role,
                  camera_sha256=[hash_array(x) for x in (image,wrist)], probabilities=probabilities,
                  class_name=physical_label, contact_last_eight=recent.tolist(), past_exact_actions=tick,
                  plus_training_inputs=0, model_updates=0, new_policy_rollouts=0))
            print('Verified frozen contact transfer', cid, tick, physical_label, flush=True)
        except (AssertionError, RuntimeError, ValueError) as error:
            errors.append(cid)
            print('Unverified contact transfer camera or physics', cid, type(error).__name__, error, flush=True)
            traceback.print_exc()
    assert not errors, errors
    write(out/'completed.json', dict(lock=sha(LOCK), slot=slot, cases=plan['groups'][slot]))


def report():
    plan = checked()
    rows = [current_receipt(cid) for cid in plan['cases']]
    assert all(rows)
    labels = Counter(r['class_name'] for r in rows)
    scored = [r for r in rows if r['class_name'] in ('held','unheld')]
    counts = {}
    for arm in transfer.ARMS:
        counts[arm] = {cls: dict(total=labels[cls], correct=sum(
            (r['probabilities'][arm] >= plan['threshold']) == (cls == 'held') for r in scored if r['class_name'] == cls))
                       for cls in ('held','unheld')}
    write(HERE/'contact_transfer_verified.json', dict(lock=sha(LOCK), rows=rows, counts=counts, labels=dict(labels),
          unsupported=plan['unsupported'], plus_training_inputs=0, model_updates=0, new_policy_rollouts=0))
    print('Frozen contact transfer at exposed alarm instants', dict(labels), counts, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze','fixture','run','report'))
    parser.add_argument('slot', type=int, nargs='?')
    args = parser.parse_args()
    if args.mode == 'run':
        run(args.slot)
    else:
        {'freeze':freeze, 'fixture':fixture, 'report':report}[args.mode]()
