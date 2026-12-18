"""Extract clean paired views at camera-observable pre-closure deadlines."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import os
import sys

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..grasp_reapproach import early_native_return as timing
from ..residual_goal_readout import extract as source


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'clean_lock.json'
INDEX = timing.OUT / 'clean_grasp_support.json'
PACKET = 8


def schedule(commands, events):
    commands = np.asarray(commands)
    assert commands.ndim == 1 and np.isin(commands, (-1, 1)).all()
    closed = commands > 0
    edges = np.flatnonzero(np.diff(np.r_[False, closed, False]))
    labels = {(r['contact_step'], r['motion_step'], r['target']) for r in events}
    proposals = {}
    for start, end in zip(edges[::2], edges[1::2], strict=True):
        roles = {target for contact, motion, target in labels if start <= contact <= motion < end}
        tick = timing.takeover_tick(int(start)+1)
        if len(roles) != 1 or tick < PACKET or closed[tick:start].any():
            continue
        role, = roles
        assert tick not in proposals
        proposals[tick] = dict(tick=tick, role=role, close_begin=int(start)+1, reopen=int(end)+1)
    return proposals


def freeze():
    bank = source.locked()
    samples = read(INDEX)
    assert bank['episodes'] == [308, 70] and samples['original_demonstrations']
    assert samples['plus_training_inputs'] == bank['plus_training_inputs'] == 0
    assert all(sha(Path(p)) == digest for p,digest in samples['sources'].items())
    scene = read(source.SCENE)
    files = [Path(__file__), HERE / 'protocol.md', HERE / 'FEATURES.sbatch', INDEX,
             source.LOCK, source.SCENE, source.POSE, Path(timing.__file__),
             timing.HERE / 'clean_carry_identity_recovery.py', timing.HERE.parent / 'scene_visual/vision.py']
    events, counts = {}, Counter()
    for path in samples['sources']:
        path = Path(path)
        if path.name != 'completed.json':
            continue
        receipt = read(path)
        assert receipt['original_clean_only'] and receipt['policy_updates'] == receipt['new_rollouts'] == 0
        task = str(receipt['task'])
        expected = {r['name'] for r in scene[task] if not r['fixed']}
        ids = {r['episode']:r for r in bank['tasks'][task]['records']}
        events[task] = {}
        for item in receipt['rows']:
            e = item['episode']
            if e not in ids:
                continue
            assert item['split'] == ids[e]['split'] and item['raw_demo'] == ids[e]['raw_demo']
            labels = sorted({(r['contact_step'],r['motion_step'],r['target']) for r in item['labels']
                             if r['target'] in expected})
            events[task][str(e)] = [dict(contact_step=a, motion_step=b, target=c) for a,b,c in labels]
            counts[item['split']] += 1
    assert set(events) == {str(t) for t in range(10)} and counts == {'train':308,'validation':70}
    write(LOCK,dict(sources={str(p):sha(p) for p in files} | samples['sources'],
                    events=events, episodes=dict(counts), plus_training_inputs=0))
    print('Frozen original clean pre-closure work', dict(counts), sha(LOCK), flush=True)


def locked():
    plan = read(LOCK)
    assert plan['plus_training_inputs'] == 0
    assert all(sha(Path(p)) == digest for p,digest in plan['sources'].items())
    return plan


def capture(encoder, env, raw, tick, roles, spec):
    from robosuite.utils.transform_utils import quat2axisangle
    from ..grasp_offset_transfer.visual_fit import sha_frame
    from ..scene_visual.validate import labels

    pose = np.r_[raw['obs/ee_states'][tick], raw['obs/gripper_states'][tick]].astype(np.float32)
    current = env.set_init_state(raw['states'][tick+1])
    actual = np.r_[current['robot0_eef_pos'],quat2axisangle(current['robot0_eef_quat'].copy()),
                   current['robot0_gripper_qpos']]
    if not labels.qualified(actual, pose, spec['limits']):
        return None
    rgb = source.raw_rgb(raw, tick)
    assert all(image.shape == (128,128,3) for image in rgb)
    targets = {name: np.asarray(env.env.object_states_dict[name].get_geom_state()['pos']).tolist()
               for name in roles}
    return dict(frame=tick,pose=pose.tolist(),targets=targets,observation_sha256=sha_frame(np.stack(rgb),pose)), encoder.grid(rgb)


def extract(task):
    import h5py
    from ..grasp_offset_transfer.visual_fit import Vision, setup
    from ..grasp_reapproach.clean_carry_identity_recovery import QuietRange
    from ..scene_visual.validate import labels, prepare_simulator_logging

    plan, originals = locked(), source.locked()
    task = str(task)
    spec = originals['tasks'][task]
    assert 'libero_10/' in spec['url'].lower() and 'libero-plus' not in spec['url'].lower()
    allocation = setup()
    out = HERE / f'task_{task}_GPU_{allocation["JobId"]}'
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(labels.ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv

    env = ControlEnv(spec['bddl'], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    env.seed(7)
    encoder = Vision()
    rows, grids, rejected, sources = [], [], [], {}
    try:
        with QuietRange(spec['url'], byte_limit=1536*1024**2) as connection, h5py.File(connection,'r') as data:
            for episode in spec['records']:
                e, split = episode['episode'], episode['split']
                raw = data['data'][episode['raw_demo']]
                expert = raw['actions'][:]
                assert len(expert) == len(raw['states']) == len(raw['obs/ee_states'])
                proof = source.ALIGN.parent / episode['source_input']
                digest = sha(proof)
                assert digest == episode['source_input_sha256']
                sources[str(proof)] = digest
                with np.load(proof,allow_pickle=False) as reference:
                    np.testing.assert_array_equal(expert[reference['raw_frames']],reference['expert_actions'])
                slots = schedule(expert[1:,6],plan['events'][task][str(e)])
                if not slots:
                    rejected.append(dict(episode=e,split=split,reason='no_unique_open_gripper_deadline'))
                    continue
                xml = raw.attrs['model_file']
                if isinstance(xml,bytes):
                    xml = xml.decode()
                env.reset_from_xml_string(labels.probe.relocated(xml,labels.probe.mine.VENDOR/'libero/libero'))
                roles = sorted({r['role'] for r in slots.values()})
                initial = capture(encoder,env,raw,0,roles,spec)
                if initial is None:
                    rejected.append(dict(episode=e,split=split,reason='initial_pose_mismatch'))
                    continue
                first, grid = initial
                first_id = len(grids)
                grids.append(grid)
                for event in slots.values():
                    current = capture(encoder,env,raw,event['tick'],[event['role']],spec)
                    if current is None:
                        rejected.append(dict(episode=e,split=split,reason='current_pose_mismatch',**event))
                        continue
                    frame, patch = current
                    rows.append(dict(episode=e,split=split,first=first,current=frame,first_grid=first_id,
                                     current_grid=len(grids),**event))
                    grids.append(patch)
                print('Verified clean pre-closure episode',task,e,len(slots),connection.downloaded,flush=True)
            downloaded = connection.downloaded
    finally:
        env.close()
    assert rows and grids
    np.savez_compressed(out/'grids.npz',grids=np.asarray(grids,dtype=np.float16))
    write(out/'rows.json',rows)
    write(out/'verified.json',dict(lock=sha(LOCK),task=int(task),sources=sources,accepted=len(rows),
                                  rejected=rejected,downloaded=downloaded,plus_training_inputs=0,
                                  assets={name:sha(out/name) for name in ('grids.npz','rows.json')}))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze','extract'))
    cli.add_argument('task',type=int,nargs='?')
    args = cli.parse_args()
    if args.mode == 'freeze':
        freeze()
    else:
        extract(args.task)
