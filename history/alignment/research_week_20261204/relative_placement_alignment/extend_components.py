"""Register causal component observations for original clean terminal releases."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import ALIGN, read, sha, write
from .fit import HERE, RAW_PLAN, REGISTRY, SPLIT, registered_rows


TERMINAL = HERE.parent / 'placement_pose_retrieval/terminal_CPU_7588782/verified.json'
EXPANDED = HERE / 'component_extension.json'


def freeze():
    proof = read(TERMINAL)
    assert proof['unique_training_episodes'] == 308 and proof['plus_inputs'] == 0
    assert all(sha(Path(path)) == digest for path, digest in proof['sources'].items())
    known = {(r['episode'], r['release'], tuple(r['goal'])) for r in registered_rows() if r['split'] == 'train'}
    train = {r['episode_index']: r['task_index'] for r in read(SPLIT)['episodes'] if r['split'] == 'train'}
    missing = defaultdict(list)
    for row in proof['rows']:
        episode, task = row['episode'], row['task']
        assert train[episode] == task
        for candidate in row['qualifying']:
            release, goal = candidate['release_raw_index'], candidate['goal']
            if (episode, release, tuple(goal)) in known:
                continue
            tick = (release - 1) // 8 * 8
            missing[str(task)].append(dict(episode=episode, release=release, tick=tick, goal=goal,
                                           raw_demo=row['raw_demo'], support_category=candidate['category']))
    assert len(known) == 273 and sum(map(len, missing.values())) == 126
    inputs = [TERMINAL, REGISTRY, SPLIT, RAW_PLAN, Path(__file__), HERE / 'EXTEND.sbatch',
              HERE.parent / 'release_orientation/register_components.py', HERE.parent / 'placement_settle/bank.py',
              ALIGN / 'v149_background_contact_replay/replay.py']
    write(EXPANDED, dict(sources={str(p): sha(p) for p in inputs}, tasks=missing,
                         previous_training_events=len(known), requested_additional_training_events=126,
                         plus_training_inputs=0, untouched_validation_events=59))


def run(task, output):
    import h5py
    from research_week_20261204.placement_settle.bank import position
    from research_week_20261204.release_orientation.measure import make_pose
    from research_week_20261204.scene_visual.validate import RangeFile, Trace, labels, prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    plan = read(EXPANDED)
    assert all(sha(Path(path)) == digest for path, digest in plan['sources'].items())
    task_events = plan['tasks'][str(task)]
    directory = output / f'task_{task}'
    directory.mkdir()
    prepare_simulator_logging(directory)
    specs = labels.checked()['tasks'][str(task)]
    by_episode = defaultdict(list)
    for event in task_events:
        by_episode[event['episode']].append(event)
    vendor = labels.probe.mine.VENDOR
    sys.path.insert(0, str(vendor))
    os.environ['LIBERO_CONFIG_PATH'] = str(ALIGN.parent / 'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv

    env = ControlEnv(specs['bddl'], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    env.seed(7)
    env.reset()
    rows, excluded = [], []
    try:
        assert 'libero_10' in specs['url'].lower() and 'libero-plus' not in specs['url'].lower()
        with RangeFile(specs['url'], byte_limit=384 * 1024**2) as stream, h5py.File(stream, 'r') as database:
            for spec in specs['records']:
                episode = spec['episode']
                if episode not in by_episode:
                    continue
                assert spec['split'] == 'train'
                demo = database['data'][spec['raw_demo']]
                xml = demo.attrs['model_file']
                xml = xml.decode() if isinstance(xml, bytes) else xml
                env.reset_from_xml_string(labels.probe.relocated(xml, vendor / 'libero/libero'))
                probe = Trace(env)
                for event in by_episode[episode]:
                    assert event['raw_demo'] == spec['raw_demo']
                    release = event['release']
                    assert demo['actions'][release-1,6] > 0 and demo['actions'][release,6] < 0
                    _, obj, receiver = event['goal']
                    body = probe.names.index(probe.subject_bodies[obj])
                    assert probe.movable[body]
                    states = []
                    for frame in (0, event['tick']):
                        observed = env.set_init_state(demo['states'][frame+1])
                        pose = np.r_[demo['obs/ee_states'][frame], demo['obs/gripper_states'][frame]]
                        if not labels.qualified(make_pose(observed), pose, specs['limits']):
                            excluded.append(dict(event, frame=frame, reason='registered pose mismatch'))
                            break
                        probe.samples.clear()
                        probe.record(env, None)
                        states.append(dict(frame=frame, pose=pose.tolist(), subject=position(env, obj).tolist(),
                                           receiver=position(env, receiver).tolist(),
                                           bilateral=bool(probe.samples[-1][1][body] == 3)))
                    if len(states) == 2:
                        rows.append(dict(episode=episode, raw_demo=spec['raw_demo'], release=release,
                                         goal=event['goal'], split='train', states=states,
                                         support_category=event['support_category']))
    finally:
        env.close()
    assert len(rows) + len(excluded) == len(task_events)
    write(directory / 'registered.json', dict(lock=sha(EXPANDED), task=task, rows=rows, excluded=excluded,
                                               plus_training_inputs=0))
    print(task, len(rows), len(excluded), flush=True)


def report(out):
    plan = read(EXPANDED)
    totals, results, rejected = {}, [], []
    files = {}
    for task in sorted(plan['tasks']):
        path = out / f'task_{task}/registered.json'
        receipt = read(path)
        assert receipt['lock'] == sha(EXPANDED) and receipt['plus_training_inputs'] == 0 and receipt['task'] == int(task)
        files[str(path)] = sha(path)
        totals[task] = dict(registered=len(receipt['rows']), excluded=len(receipt['excluded']))
        results.extend(receipt['rows'])
        rejected.extend(receipt['excluded'])
    assert len(results) + len(rejected) == plan['requested_additional_training_events']
    roles = Counter('/'.join(r['goal']) for r in results)
    write(out / 'verified.json', dict(lock=sha(EXPANDED), assets=files, summary=totals, placement_roles=roles,
             new_training_events=len(results), rejected_events=len(rejected), unchanged_validation_events=59,
             plus_training_inputs=0))
    print(len(results), len(rejected), dict(roles), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'report'))
    parser.add_argument('output', type=Path, nargs='?')
    parser.add_argument('task', type=int, nargs='?')
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze()
    elif args.mode == 'run':
        run(args.task, args.output)
    else:
        report(args.output)
