"""Replay only new clean donor choices after a verified uncertainty export."""
import json
import os
from pathlib import Path
import random
import sys

import h5py
import numpy as np

from research_week_20261204.scene_visual.validate import RangeFile, labels, load, prepare_simulator_logging
from .clean import VISUAL, rollout, signature
from .risk_selection import ARMS, rank_with_risk
from .selection import HERE, donor_annotations, read, sha


def run(t, out, primary, variance_dir):
    frozen = read(HERE/'risk_clean_lock.json')
    assert all(sha(p)==h for p,h in frozen.items())
    original = read(primary/'verified.json')
    assert original['protocol']==sha(HERE/'protocol.md')
    fit = read(variance_dir/'verified.json')
    assert fit['protocol']==sha(HERE/'uncertainty_protocol.md')
    path = variance_dir/'validation_trace.json'
    assert sha(path)==fit['assets'][str(path)]
    uncertainty = read(path)
    dest = out / f'task_{t}'
    dest.mkdir()
    prepare_simulator_logging(dest)
    file = primary/f'task_{t}/trials.jsonl'
    assert sha(file)==original['raw_evidence'][str(file.relative_to(HERE.parents[2]))]
    old = {}
    for line in file.read_text().splitlines():
        v = json.loads(line)
        old.setdefault(v['episode'], {})[v['arm']] = v

    split, library = load(t)
    phases = donor_annotations(t, split['names'], library)
    donors = {v['e']: v for v in library}
    vf = VISUAL/'GPU_7557977/validation_predictions.json'
    assert sha(vf)==read(vf.parent/'verified.json')['assets'][str(vf)]
    points = read(vf)
    spec = labels.checked()['tasks'][str(t)]
    raw = {v['episode']:v for v in spec['records']}
    sys.path.insert(0, str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(labels.ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    def pose(obs):
        return np.r_[obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat'].copy()),
                     obs['robot0_gripper_qpos']]

    with RangeFile(spec['url'], byte_limit=384*1024**2) as stream, h5py.File(stream,'r') as db:
        for e in split['val_ids']:
            assert e not in donors and raw[e]['split']=='validation'
            assert uncertainty[str(e)]['task']==points[str(e)]['task']==t
            xy = np.asarray(points[str(e)]['dino'])
            spread = np.asarray(uncertainty[str(e)]['trace'])*fit['scale']
            prior = old[e]
            cached = {v['source']:v for v in prior.values()}
            demo = db['data'][raw[e]['raw_demo']]
            s0, s1 = demo['states'][:2]
            warm = demo['actions'][0]
            xml = demo.attrs['model_file']
            if isinstance(xml,bytes):
                xml = xml.decode()
            xml = labels.probe.relocated(xml,(labels.probe.mine.VENDOR/'libero/libero').resolve())
            for arm in ARMS:
                random.seed(7)
                np.random.seed(7)
                env = ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
                try:
                    env.seed(7)
                    env.reset()
                    env.reset_from_xml_string(xml)
                    env.set_init_state(s0)
                    env.step(warm.tolist())
                    obs = env.set_init_state(s1)
                    robot = env.robots[0]
                    robot.controller.update(force=True)
                    start = pose(obs)
                    d = env.sim.data
                    initial = list(map(signature, (env.sim.get_state().flatten(), d.ctrl,
                        d.qacc_warmstart, start, robot.controller.goal_pos, robot.controller.goal_ori,
                        robot.gripper.current_action)))
                    assert initial==prior['geometry']['initial']
                    if arm == ARMS[0]:
                        choice, scores = rank_with_risk(library, phases, start, xy, spread)
                        assert all(choice[a]==v['source'] for a,v in prior.items())
                        (dest/f'episode_{e}_scores.json').write_text(json.dumps(scores))
                    new = choice[arm]
                    reused = new in cached
                    if not reused:
                        cached[new] = rollout(env, obs, pose, donors[new], start, xy)
                    value = cached[new]
                finally:
                    env.close()
                row = dict(episode=e,task=t,arm=arm,initial=initial,source=new,
                           success=value['success'],steps=value['executed'],
                           commands=value['commands'], reused=bool(reused))
                with (dest/'trials.jsonl').open('a') as f:
                    f.write(json.dumps(row)+'\n')
    print('complete covariance-aware clean replays',t,flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]))
