"""Recover three-dimensional release targets from the registered clean-only examples."""
import json
import os
from pathlib import Path
import sys

import h5py
import numpy as np

from research_week_20261204.pre_release_geometry.control import load_events
from research_week_20261204.scene_visual.validate import RangeFile, labels, load, prepare_simulator_logging


def position(env, name):
    return np.asarray(env.env.object_states_dict[name].get_geom_state()['pos']).copy()


def run(t,out):
    dest=out/f'task_{t}'
    dest.mkdir()
    prepare_simulator_logging(dest)
    s,library=load(t)
    records=load_events(t)
    spec=labels.checked()['tasks'][str(t)]
    by={r['episode']:r for r in spec['records']}
    assert set(map(int,records)) <= set(s['train_ids'])
    assert not set(map(int,records)) & set(s['val_ids'])
    donors={v['e']:v for v in library}
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH']=str(labels.ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    rows=[]
    env.seed(7)
    env.reset()
    try:
        with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
            for e,events in sorted(records.items(),key=lambda z:int(z[0])):
                ep=int(e)
                assert by[ep]['split']=='train'
                g=db['data'][by[ep]['raw_demo']]
                xml=g.attrs['model_file']
                if isinstance(xml,bytes):xml=xml.decode()
                env.reset_from_xml_string(labels.probe.relocated(xml,(labels.probe.mine.VENDOR/'libero/libero').resolve()))
                for ev in events:
                    r=int(ev['release'])
                    cmd=donors[ep]['cmd'][:,6]
                    assert cmd[r-2]>0 and cmd[r-1]<0
                    env.set_init_state(g['states'][r])
                    target=position(env,ev['subject'])-position(env,ev['target'])
                    np.testing.assert_array_equal(target[:2],ev['end'])
                    rows.append(dict(episode=ep,phase=r-1,goal=ev['goal'],target_xyz=target.tolist()))
    finally:
        env.close()
    (dest/'targets.json').write_text(json.dumps(dict(rows=rows,train_ids=s['train_ids']))+'\n')
    print('qualified registered pre-opening XYZ',t,len(rows),flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]))
