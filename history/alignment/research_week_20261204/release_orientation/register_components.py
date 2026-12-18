"""Register first and pre-release component labels from original clean demonstrations."""

import os
from pathlib import Path
import sys

import h5py
import numpy as np

from simulator_logging import prepare_simulator_logging
from v33.common import ROOT, sha, write
from research_week_20261204.grasp_handoff.model import read
from research_week_20261204.placement_settle.bank import position
from research_week_20261204.scene_visual.validate import RangeFile, Trace, labels, load
from .measure import HERE, W, make_pose


def register(task, out):
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    folder = out/f'task_{task}'
    folder.mkdir()
    prepare_simulator_logging(folder)
    bank = W/'release_verification/recovery_7559921'
    source = bank/f'task_{task}/records.json'
    lock = read(HERE/'component_label_sources.json')
    assert sha(source) == lock['tasks'][str(task)]
    split,_ = load(task)
    actual = {e:s for s in ('train','validation') for e in split['train_ids' if s=='train' else 'val_ids']}
    events = {}
    for row in read(source)['events']:
        if row['label'] != 'placed':
            continue
        assert row['split'] == actual[row['episode']]
        events.setdefault(row['episode'],[]).append(row)
    results,excluded = [],[]
    if events:
        spec = labels.checked()['tasks'][str(task)]
        sys.path.insert(0,str(labels.probe.mine.VENDOR))
        os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
        from libero.libero.envs.env_wrapper import ControlEnv

        env = ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
        env.seed(7)
        env.reset()
        try:
            with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
                for record in spec['records']:
                    e = record['episode']
                    if e not in events:
                        continue
                    assert record['split'] == actual[e]
                    demo = db['data'][record['raw_demo']]
                    xml = demo.attrs['model_file']
                    if isinstance(xml,bytes):
                        xml = xml.decode()
                    env.reset_from_xml_string(labels.probe.relocated(xml,labels.probe.mine.VENDOR/'libero/libero'))
                    sensor = Trace(env)
                    for ev in events[e]:
                        assert ev['raw_demo'] == record['raw_demo']
                        release = ev['release']
                        assert demo['actions'][release-1,6] > 0 and demo['actions'][release,6] < 0
                        # Donor command zero corresponds to raw action one.
                        tick = (release-1)//8*8
                        group,subject,receiver = ev['goal']
                        index = split['names'].index(receiver)
                        body = sensor.names.index(sensor.subject_bodies[subject])
                        states = []
                        for frame in (0,tick):
                            obs = env.set_init_state(demo['states'][frame+1])
                            pose = np.r_[demo['obs/ee_states'][frame],demo['obs/gripper_states'][frame]]
                            if not labels.qualified(make_pose(obs),pose,spec['limits']):
                                excluded.append(dict(episode=e,split=actual[e],release=release,goal=ev['goal'],
                                                     frame=frame,reason='raw observation/pose mismatch'))
                                break
                            sensor.samples.clear()
                            sensor.record(env,None)
                            states.append(dict(frame=frame,pose=pose.tolist(),subject=position(env,subject).tolist(),
                                               receiver=position(env,receiver).tolist(),
                                               bilateral=bool(sensor.samples[-1][1][body]==3)))
                        if len(states)==2:
                            results.append(dict(episode=e,split=actual[e],release=release,goal=ev['goal'],
                                                role=index,raw_demo=record['raw_demo'],states=states))
        finally:
            env.close()
    assert len(results)+len(excluded) == sum(map(len,events.values()))
    write(folder/'registered.json',dict(task=task,rows=results,excluded=excluded,source=sha(source)))
    print(task,len(results),len(excluded),flush=True)


def seal(out):
    assets = {}
    episodes = dict(train=set(),validation=set())
    counts = dict(train=0,validation=0)
    excluded = 0
    for t in range(10):
        f = (out/f'task_{t}/registered.json').absolute()
        d = read(f)
        keys = {(r['episode'],r['release'],tuple(r['goal'])) for r in d['rows']}
        assert d['task'] == t and len(keys) == len(d['rows'])
        for r in d['rows']:
            episodes[r['split']].add(r['episode'])
            counts[r['split']]+=1
        assets[str(f)] = sha(f)
        excluded += len(d['excluded'])
    assert not episodes['train'] & episodes['validation']
    write(out/'verified.json',dict(assets=assets,episodes={k:sorted(v) for k,v in episodes.items()},events=counts,
                                  excluded_pose_mismatch=excluded,plus_inputs=0,
                                  protocol=sha(HERE/'component_label_protocol.md'),code=sha(Path(__file__)),
                                  source_lock=sha(HERE/'component_label_sources.json')))
    print(counts,{k:len(v) for k,v in episodes.items()},flush=True)


if __name__ == '__main__':
    out = Path(sys.argv[2])
    if sys.argv[1] == 'seal':
        seal(out)
    else:
        register(int(sys.argv[1]),out)
