"""Match original clean states, raw camera frames and target identities."""

import os
from pathlib import Path
import sys

import h5py
import numpy as np

from v33.common import ROOT, sha, write
from simulator_logging import prepare_simulator_logging
from research_week_20261204.grasp_handoff.model import read
from research_week_20261204.grasp_aware_retrieval.selection import SOURCE
from research_week_20261204.scene_visual.validate import RangeFile, labels, load
from research_week_20261204.placement_settle.bank import position

HERE=Path(__file__).resolve().parent


def run(t, out):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    folder=out/f'task_{t}'
    folder.mkdir()
    prepare_simulator_logging(folder)
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    split,_=load(t)
    train,val=map(set,(split['train_ids'],split['val_ids']))
    assert not train&val
    source,=SOURCE.glob(f'CPU_*_t{t}/completed.json')
    assert sha(source)==read(SOURCE/'verified.json')['sources'][str(source)]
    first={}
    for record in read(source)['rows']:
        e=record['episode']
        if e in train|val:
            assert record['split']==('train' if e in train else 'validation')
            a=min(record['labels'],key=lambda q:(q['contact_step'],q['target']))
            assert a['target'] in split['names'] and e not in first
            first[e]=a
    assert first.keys()==train|val
    spec=labels.checked()['tasks'][str(t)]
    env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(7)
    env.reset()
    rows=[]
    try:
        with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
            for r in spec['records']:
                e=r['episode']
                if e not in first:
                    continue
                event=first[e]
                assert r['split']==('train' if e in train else 'validation')
                frame=max(0,(event['contact_step']-32)//8*8)
                name=event['target']
                demo=db['data'][r['raw_demo']]
                xml=demo.attrs['model_file']
                if isinstance(xml,bytes):
                    xml=xml.decode()
                env.reset_from_xml_string(labels.probe.relocated(xml,labels.probe.mine.VENDOR/'libero/libero'))
                xyz=[]
                for f in (0,frame):
                    obs=env.set_init_state(demo['states'][f+1])
                    observed=np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),
                                   obs['robot0_gripper_qpos']]
                    saved=np.r_[demo['obs/ee_states'][f],demo['obs/gripper_states'][f]]
                    assert labels.qualified(observed,saved,spec['limits']),(t,e,f)
                    xyz.append(position(env,name).tolist())
                rows.append(dict(episode=e,split=r['split'],role=name,frame=frame,contact=event['contact_step'],
                                 target_xyz=xyz[1],first_xyz=xyz[0]))
    finally:
        env.close()
    assert {r['episode'] for r in rows}==train|val and len(rows)==len(first)
    write(folder/'registered.json',dict(task=t,rows=rows,train=len(train),validation=len(val),
                                       sources={str(f):sha(f) for f in (source,Path(__file__),HERE/'protocol.md')}))
    print(t,len(train),len(val),flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]))
