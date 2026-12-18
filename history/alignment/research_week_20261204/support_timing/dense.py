"""Determine whether original eight-action boundaries miss brief clean support."""

from pathlib import Path
import os
import sys

import h5py
import numpy as np

from research_week_20261204.scene_visual.validate import RangeFile, Trace, labels, prepare_simulator_logging
from research_week_20261204.scene_retrieval_alignment.full_panel import read, sha, write
from .export import GOALS, detail, geometry


def run(task, source):
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    def look(obs):
        return np.r_[obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat'].copy()),
                     obs['robot0_gripper_qpos']]

    data = read(source)
    selected = {}
    for r in data['rows']:
        if r['split'] != 'validation':
            continue
        assert selected.setdefault(r['episode'],r['opening']) == r['opening']
    spec = labels.checked()['tasks'][str(task)]
    env = ControlEnv(spec['bddl'], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    env.seed(7)
    env.reset()
    tagged = []
    try:
        with RangeFile(spec['url'], byte_limit=384*1024**2) as stream, h5py.File(stream,'r') as db:
            for row in spec['records']:
                episode = row['episode']
                if episode not in selected:
                    continue
                assert row['split'] == 'validation'
                episode_group = db['data'][row['raw_demo']]
                raw = episode_group['actions'][1:,6]
                pose = np.c_[episode_group['obs/ee_states'][:],episode_group['obs/gripper_states'][:]][:len(raw)]
                model = episode_group.attrs['model_file']
                if isinstance(model, bytes):
                    model = model.decode()
                env.reset_from_xml_string(labels.probe.relocated(model, labels.probe.mine.VENDOR/'libero/libero'))
                sensor = Trace(env)
                info = geometry(env, GOALS[task], sensor)
                opening = selected[episode]
                dense, causal_boundaries = [], []
                for k in range(max(8,opening-32),opening):
                    if raw[k-1] <= 0:
                        continue
                    obs = env.set_init_state(episode_group['states'][k+1])
                    assert labels.qualified(look(obs), pose[k], spec['limits'])
                    value = detail(env, obs, look, GOALS[task], sensor, info, pose, k)
                    if value['support']:
                        dense.append(k)
                    if k%8==0:
                        causal_boundaries.append(k)
                actual = [r['frame'] for r in data['rows'] if r['episode']==episode and r['support'] and r['lead']>0]
                assert set(actual) == set(dense) & set(causal_boundaries)
                support = set(dense)
                stable_starts = [k for k in dense if {k+1,k+2}<=support]
                forecast_from = [k for k in causal_boundaries if any(k<start<=k+7 for start in stable_starts)]
                tagged.append(dict(episode=episode, source_opening=opening, support=dense,
                                   packet_support=actual, stable_support_starts=stable_starts,
                                   earlier_packet_for_forecast=forecast_from))
    finally:
        env.close()
    assert len(tagged)==len(selected)
    return dict(episodes=tagged, any_dense_support=sum(bool(r['support']) for r in tagged),
                any_packet_support=sum(bool(r['packet_support']) for r in tagged),
                any_stable_dense=sum(bool(r['stable_support_starts']) for r in tagged),
                stable_forecastable_when_unobserved=sum(bool(r['earlier_packet_for_forecast'] and not r['packet_support'])
                                                       for r in tagged),
                no_target_release=[r for r in data['no_target_release'] if r['split']=='validation'])


def main(out, exported):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    out.mkdir()
    prepare_simulator_logging(out)
    os.environ['LIBERO_CONFIG_PATH'] = str(labels.ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    proof = read(exported/'verified.json')
    result = {}
    for task in GOALS:
        src = exported/f'task_{task}.json'
        assert sha(src)==proof['assets'][str(src)]
        result[str(task)] = run(task,src)
        print(task,{k:v for k,v in result[str(task)].items() if k!='episodes'},flush=True)
    write(out/'verified.json',dict(tasks=result, plus_training_inputs=0, export=sha(exported/'verified.json'),
                                   scope='Dense validation-only oracle; no altered inference cadence or fitting'))


if __name__=='__main__':
    main(*(Path(x).absolute() for x in sys.argv[1:]))
