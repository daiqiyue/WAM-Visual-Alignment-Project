"""Register the earlier physical targets for the existing clean validation events."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from research_week_20261204.camera_geometry_gate.qualify import ALIGN, read, sha, write
from research_week_20261204.relative_placement_alignment import fit
from .clean_early_labels import LEADS


HERE = Path(__file__).resolve().parent
PLAN = HERE / 'validation_execution.json'


def freeze():
    assert not PLAN.exists()
    rows = [r for r in fit.registered_rows() if r['split'] == 'validation']
    split = read(fit.SPLIT)['episodes']
    training = {r['episode_index'] for r in split if r['split'] == 'train'}
    validation = {r['episode_index'] for r in split if r['split'] == 'validation'}
    assert len(rows) == 59 and len(training) == 308 and not training & validation
    assert {r['episode'] for r in rows} <= validation
    files = [Path(__file__), HERE / 'VALIDATION_LABELS.sbatch', fit.REGISTRY, fit.SPLIT, Path(fit.__file__),
             ALIGN / 'v149_background_contact_replay/replay.py']
    events = [{key: r[key] for key in ('episode', 'task', 'release', 'goal', 'raw_demo')} for r in rows]
    write(PLAN, dict(sources={str(p): sha(p) for p in files}, events=events, leads=list(LEADS),
                     training_episodes=sorted(training), plus_training_inputs=0, model_updates=0))
    print('Frozen independent clean validation events', len(events), sha(PLAN), flush=True)


def register(task, out):
    import h5py
    from research_week_20261204.placement_settle.bank import position
    from research_week_20261204.release_orientation.measure import make_pose
    from research_week_20261204.scene_visual.validate import RangeFile, labels
    from simulator_logging import prepare_simulator_logging
    from v149_background_contact_replay.replay import Trace

    plan = read(PLAN)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    assert all(sha(Path(p)) == digest for p, digest in plan['sources'].items())
    spec = labels.checked()['tasks'][str(task)]
    assert 'libero_10' in spec['url'].lower() and 'libero-plus' not in spec['url'].lower()
    events = defaultdict(list)
    for event in plan['events']:
        if event['task'] == task:
            assert event['episode'] not in plan['training_episodes']
            events[event['episode']].append(event)
    dest = out / f'task_{task}'
    dest.mkdir()
    prepare_simulator_logging(dest)
    rows = []
    if events:
        vendor = labels.probe.mine.VENDOR
        sys.path.insert(0, str(vendor))
        os.environ['LIBERO_CONFIG_PATH'] = str(labels.ROOT / 'phase1/configs/libero')
        from libero.libero.envs import env_wrapper
        assert Path(env_wrapper.__file__).resolve().is_relative_to(vendor)
        env = env_wrapper.ControlEnv(spec['bddl'], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
        env.seed(7)
        env.reset()
        try:
            with RangeFile(spec['url'], byte_limit=128 * 1024**2) as stream, h5py.File(stream, 'r') as database:
                records = {r['episode']: r for r in spec['records']}
                for episode, group in sorted(events.items()):
                    record = records[episode]
                    assert record['split'] == 'validation'
                    demo = database['data'][record['raw_demo']]
                    xml = demo.attrs['model_file']
                    if isinstance(xml, bytes):
                        xml = xml.decode()
                    env.reset_from_xml_string(labels.probe.relocated(xml, vendor / 'libero/libero'))
                    trace = Trace(env)
                    for event in group:
                        assert event['raw_demo'] == record['raw_demo']
                        release = event['release']
                        assert demo['actions'][release - 1, 6] > 0 and demo['actions'][release, 6] < 0
                        subject, receiver = event['goal'][1:]
                        body = trace.names.index(trace.subject_bodies[subject])
                        for lead in LEADS:
                            frame = release - 1 - lead
                            row = dict(event, frame=frame, lead=lead)
                            if frame < 0:
                                rows.append(dict(row, status='before_start'))
                                continue
                            pose = make_pose(env.set_init_state(demo['states'][frame + 1]))
                            stored = np.r_[demo['obs/ee_states'][frame], demo['obs/gripper_states'][frame]]
                            if not labels.qualified(pose, stored, spec['limits']):
                                rows.append(dict(row, status='pose_registration'))
                                continue
                            trace.samples.clear()
                            trace.record(env, None)
                            contact = trace.samples[-1][1][body] == 3
                            obj, target = position(env, subject), position(env, receiver)
                            hand = Rotation.from_rotvec(pose[3:6]).inv().apply(obj - pose[:3])
                            rows.append(dict(row, status='valid' if contact else 'no_bilateral_contact', pose=pose.tolist(),
                                             receiver_relative=(obj - target).tolist(), hand_relative=hand.tolist()))
        finally:
            env.close()
    write(dest / 'labels.json', dict(plan=sha(PLAN), task=task, rows=rows))
    print(task, dict(Counter(r['status'] for r in rows)), flush=True)


def report(out):
    parts = sorted(out.glob('task_*/labels.json'))
    records = [read(p) for p in parts]
    assert {r['task'] for r in records} == set(range(10)) and all(r['plan'] == sha(PLAN) for r in records)
    rows = [row for record in records for row in record['rows']]
    def key(r):
        return (r['episode'], r['task'], r['release'], tuple(r['goal']))
    expected = {(key(r), lead) for r in read(PLAN)['events'] for lead in LEADS}
    assert {(key(r), r['lead']) for r in rows} == expected and len(rows) == len(expected)
    coverage = {str(lead): dict(Counter(r['status'] for r in rows if r['lead'] == lead)) for lead in LEADS}
    write(out / 'verified.json', dict(plan=sha(PLAN), events=59, coverage=coverage,
                                     assets={str(p): sha(p) for p in parts}, plus_inputs=0, model_updates=0))
    print(coverage, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('freeze', 'register', 'report'))
    cli.add_argument('out', type=Path, nargs='?')
    cli.add_argument('task', type=int, nargs='?')
    args = cli.parse_args()
    if args.mode == 'freeze':
        freeze()
    elif args.mode == 'register':
        register(args.task, args.out)
    else:
        report(args.out)
