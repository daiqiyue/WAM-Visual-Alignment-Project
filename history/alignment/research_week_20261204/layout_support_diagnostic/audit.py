"""Measure the native landmark grid's geometric support on completed diagnostic panels."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import os
from pathlib import Path
import random
from shutil import copyfile
import sys

import numpy as np

from ..camera_geometry_gate.qualify import ALIGN, read, sha, write


HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
PANELS = {'A': WEEK / 'independent_registration/execution.json',
          'B': WEEK / 'heldout_reporting/confirmation_policy_lock.json'}
ROWS = WEEK / 'paper_evidence/completed_panel_evidence/paired_cases.csv'
VERIFIED_PAPER = ROWS.with_name('verified.json')
SCENE = WEEK / 'scene_visual'
TRAIN = SCENE / 'bank_7557976'
MODELS = SCENE / 'GPU_7557977/models.json'
INSTRUCTIONS = WEEK / 'motion_direct/clean_motion_weights.json'
PARENT = HERE / 'execution.json'
LOCK = HERE / 'execution_v2.json'
REPLICA = WEEK / 'heldout_reporting/order_replication_lock.json'
FIRST_RUN = HERE / 'CPU_7600325'
SHARDS = 5


def freeze():
    proof = read(VERIFIED_PAPER)
    assert not proof['plus_training_inputs'] and proof['shared_physical_starts'] == 0
    assert read(MODELS.with_name('verified.json'))['assets'][str(MODELS)] == sha(MODELS)
    previous = read(PARENT)
    snapshot = HERE / 'audit_7600325.py'
    assert sha(snapshot) == previous['sources'][str(Path(__file__))]
    assert proof['sources'][str(REPLICA)] == sha(REPLICA)
    cpu_references = read(REPLICA)['references']
    available = {}
    with ROWS.open(newline='') as handle:
        for row in csv.DictReader(handle):
            available[row['panel'], row['case'], int(row['order'])] = row
    keys = {}
    for panel, path in PANELS.items():
        source = read(path)
        assert source['plus_training_inputs'] == 0
        assert proof['sources'][str(path)] == sha(path)
        for cid, record in source['records'].items():
            case = record['case']
            if case['category'] not in ('Clean', 'Objects Layout'):
                continue
            outcomes = []
            for order in range(3):
                row = available[panel, cid, order]
                assert row['physics'] == record['witness']['post_warmup_simulator_state_sha256']
                assert row['category'] == case['category'] and int(row['task']) == case['task_index']
                outcomes.append({actor: int(row[actor]) for actor in ('native', 'router')})
            actor = available[panel, cid, 0]['actor']
            assert all(available[panel, cid, order]['actor'] == actor for order in range(3))
            assert cid not in keys
            keys[cid] = dict(record, panel=panel, actor=actor, outcomes=outcomes)
            assert keys[cid] == previous['cases'][cid]
            if 'instruction' not in record['witness']:
                assert panel == 'B'
                first = cpu_references[cid]['first']
                assert all(first[k] == v for k, v in record['witness'].items())
                keys[cid]['witness'] = dict(record['witness'], instruction=first['instruction'])
    expected = {(panel, category, task): 2 for panel in PANELS for category in ('Clean', 'Objects Layout')
                for task in range(10)}
    assert Counter((r['panel'], r['case']['category'], r['case']['task_index']) for r in keys.values()) == expected
    sources = [Path(__file__), *PANELS.values(), ROWS, VERIFIED_PAPER, MODELS, MODELS.with_name('verified.json'),
               INSTRUCTIONS, HERE / 'protocol.md', HERE / 'AUDIT.sbatch',
               ALIGN / 'expanded_plus/environment.py', ALIGN / 'evaluation_exposure/smoke_layout_reset.py',
               PARENT, snapshot, REPLICA, HERE / 'protocol_7600325.md']
    reuse = {}
    for path in sorted(FIRST_RUN.glob('shard_*/*.json')):
        old = read(path)
        record = keys[old['case']]
        assert old['case'] not in reuse and old['physics'] == record['witness']['post_warmup_simulator_state_sha256']
        assert old['results'] == record['outcomes'] and old['actor'] == record['actor']
        assert old['panel'] == record['panel'] and old['category'] == record['case']['category']
        reuse[old['case']] = str(path)
        sources.append(path)
    assert len(reuse) == 41
    for task in range(10):
        bank = TRAIN / f'task_{task}/library.npz'
        bound = bank.with_name('verified.json')
        assert read(bound)['bank'] == sha(bank)
        sources.extend((bank, bound))
    write(LOCK, dict(sources={str(p): sha(p) for p in sources}, cases=keys, num_cases=len(keys), reuse=reuse,
                     new_policy_rollouts=0, scored_rollouts=0, plus_training_inputs=0,
                     live_broad_cases_accessed=0))
    print('Frozen complete clean and layout groups from the two exposed panels', len(keys), flush=True)


def checked():
    plan = read(LOCK)
    assert all(sha(Path(p)) == digest for p, digest in plan['sources'].items())
    assert plan['num_cases'] == len(plan['cases']) == 80
    assert plan['scored_rollouts'] == plan['plus_training_inputs'] == plan['live_broad_cases_accessed'] == 0
    return plan


def model_bounds(landmark):
    if landmark['fixed']:
        center = np.array(landmark['mean'][:2])
        return center, center
    points = np.array(landmark['points'])
    assert points.shape == (81, 3) and np.allclose(np.ptp(points, axis=0), [.08, .08, 0])
    return points[:, :2].min(0), points[:, :2].max(0)


def lower_bound(point, bounds):
    low, high = bounds
    miss = np.maximum(np.maximum(low - point, point - high), 0)
    return float(np.linalg.norm(miss))


def task_bank(task, model):
    folder = TRAIN / f'task_{task}'
    receipt = read(folder / 'verified.json')
    names = [m['name'] for m in model]
    assert names == receipt['names']
    assert not set(receipt['train_ids']) & set(receipt['val_ids'])
    with np.load(folder / 'library.npz', allow_pickle=False) as data:
        selected = receipt['train_ids']
        points = np.stack([data[f'e{e}_points'] for e in selected])
        pose = np.stack([data[f'e{e}_pose'][0] for e in selected])
    return names, points, pose


def restore(env_type, record, expected_names):
    from expanded_plus.environment import official_state
    from evaluation_exposure.smoke_layout_reset import WARMUP, digest_array
    from robosuite.utils.transform_utils import quat2axisangle
    import torch

    case, witness = record['case'], record['witness']
    assert case['seed'] == 7 and case['category'] in ('Clean', 'Objects Layout')
    seed = case['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = env_type(bddl_file_name=case['virtual_bddl'], has_renderer=False, has_offscreen_renderer=False,
                   use_camera_obs=False)
    try:
        env.seed(seed)
        env.reset()
        env.set_init_state(official_state(case))
        for _ in range(10):
            obs, _, _, _ = env.env.step(WARMUP)
        assert not any(k.endswith('_image') for k in obs)
        exact = digest_array(env.get_sim_state())
        assert exact == witness['post_warmup_simulator_state_sha256'], (case['case_id'], exact)
        assert bool(env.check_success()) == witness['goal_before_policy'] is False
        assert env.noise == case['expected_noise_code']
        states = env.env.object_states_dict
        landmarks = np.stack([np.asarray(states[name].get_geom_state()['pos']).copy() for name in expected_names])
        pose = np.r_[obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat'].copy()), obs['robot0_gripper_qpos']]
        assert pose.shape == (8,) and np.isfinite(landmarks).all()
        return landmarks, pose, exact
    finally:
        env.close()


def measure(record, model, bank, env_type):
    names, training_xyz, training_poses = bank
    truth, pose, exact = restore(env_type, record, names)
    landmarks = []
    for index, (head, xyz) in enumerate(zip(model, truth, strict=True)):
        bounds = model_bounds(head)
        train = training_xyz[:, index]
        landmarks.append(dict(name=head['name'], fixed=head['fixed'], true_xyz=xyz.tolist(),
                              world_xy_min=bounds[0].tolist(), world_xy_max=bounds[1].tolist(),
                              unavoidable_xy_error_cm=100 * lower_bound(xyz[:2], bounds),
                              train_outside_learned_xy=sum(lower_bound(v[:2], bounds) > 1e-4 for v in train),
                              train_count=len(train),
                              fixed_xyz_error_cm=100 * float(np.linalg.norm(xyz-head['mean'])) if head['fixed'] else None))
    relatives = (truth[None, :, :] - pose[None, None, :3]) - (training_xyz - training_poses[:, None, :3])
    closest = 100 * float(np.min(np.sqrt(np.mean(np.sum(relatives**2, axis=-1), axis=-1))))
    case = record['case']
    return dict(case=case['case_id'], panel=record['panel'], category=case['category'], task=case['task_index'],
                actor=record['actor'], results=record['outcomes'], physics=exact, landmarks=landmarks,
                nearest_clean_relative_xyz_rms_cm=closest)


def run(root, shard):
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    plan = checked()
    folder = root / f'shard_{shard}'
    folder.mkdir()
    prepare_simulator_logging(folder)
    torch.set_num_threads(1)
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    sys.path.insert(0, str(VENDOR))
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(VENDOR)
    models = read(MODELS)
    tasks = read(INSTRUCTIONS)['instruction_map']
    usable = [r for r in plan['cases'].values() if r['case']['task_index'] % SHARDS == shard]
    assert len(usable) == 16
    bank = {}
    for row in usable:
        cid = row['case']['case_id']
        if cid in plan['reuse']:
            copyfile(plan['reuse'][cid], folder / f'{cid}.json')
            print('Reused headless archived layout', row['panel'], cid, flush=True)
            continue
        task = tasks[row['witness']['instruction']]
        heads = models[str(task)]
        if task not in bank:
            bank[task] = task_bank(task, heads)
        rec = measure(row, heads, bank[task], env_wrapper.ControlEnv)
        write(folder / f"{row['case']['case_id']}.json", rec)
        print('Headless archived layout', rec['panel'], rec['case'], flush=True)


def describe(rows):
    errors = np.array([max(goal['unavoidable_xy_error_cm'] for goal in r['landmarks']) for r in rows])
    movable_errors = [max((goal['unavoidable_xy_error_cm'] for goal in r['landmarks'] if not goal['fixed']), default=0)
                      for r in rows]
    fixed = [max((goal['unavoidable_xy_error_cm'] for goal in r['landmarks'] if goal['fixed']), default=0) for r in rows]
    closest = [r['nearest_clean_relative_xyz_rms_cm'] for r in rows]
    return dict(cases=len(rows), any_above_1cm=int((errors > 1).sum()), movable_above_1cm=sum(x > 1 for x in movable_errors),
                fixed_above_1cm=sum(x > 1 for x in fixed),
                median_case_max_error_cm=float(np.median(errors)) if len(errors) else None,
                maximum_case_error_cm=float(np.max(errors)) if len(errors) else None,
                median_nearest_clean_rms_cm=float(np.median(closest)) if closest else None)


def report(root):
    plan = checked()
    summaries, sources = defaultdict(list), {}
    rows = []
    for path in sorted(root.glob('shard_*/**/plus_long_*.json')) + sorted(root.glob('shard_*/**/clean_*.json')):
        row = read(path)
        expected = plan['cases'][row['case']]
        assert row['physics'] == expected['witness']['post_warmup_simulator_state_sha256']
        assert row['results'] == expected['outcomes']
        rows.append(row)
        sources[str(path)] = sha(path)
        category, panel = row['category'], row['panel']
        summaries[(panel, category)].append(row)
        if category == 'Objects Layout' and row['actor'] == 'retrieval':
            delta = sum(v['router'] - v['native'] for v in row['results'])
            label = 'retrieval fewer successes' if delta < 0 else 'retrieval other'
            summaries[(panel, label)].append(row)
    ids = {r['case'] for r in rows}
    assert len(rows) == len(ids) == 80 and ids == plan['cases'].keys()
    summary = {f'{panel} / {category}': describe(rows) for (panel, category), rows in summaries.items()}
    write(root / 'verified.json', dict(lock=sha(LOCK), sources=sources, results=summary, rows=rows,
                                      previously_measured_cases_reused=len(plan['reuse']),
                                      newly_restored_cases=len(rows)-len(plan['reuse']),
                                      new_policy_rollouts=0, plus_training_inputs=0, rendered_observations=0))
    print('Measured geometric support on all fixed layout and clean starts', summary, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'report'))
    parser.add_argument('--root', type=Path)
    parser.add_argument('--shard', type=int)
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze()
    elif args.mode == 'run':
        run(args.root, args.shard)
    else:
        report(args.root)
