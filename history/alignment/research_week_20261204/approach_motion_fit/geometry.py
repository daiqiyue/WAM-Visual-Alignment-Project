"""Register only scheduled clean physics states and measure their target positions."""
import json
import os
import sys
from pathlib import Path
import h5py
import numpy as np
from v318_original_grasp_events.labels import qualified, probe, Trace, RangeFile
from research_week_20261204.causal_approach.gate import read, sha
from simulator_logging import prepare_simulator_logging

HERE=Path(__file__).resolve().parent
ALIGN=HERE.parents[1]


def collect(task,dest):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    out=dest/f'task_{task:02d}'
    out.mkdir()
    os.environ['LIBERO_CONFIG_PATH']=str(ALIGN.parent/'phase1/configs/libero')
    sys.path.insert(0,str(probe.mine.VENDOR))
    prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle
    plan=read(ALIGN/'v318_original_grasp_events/plan.json')['tasks'][str(task)]
    selection=read(ALIGN/'v320_contact_lead_visual_probe/plan.json')['tasks'][str(task)]['samples']
    byep={s['episode']:s for s in selection}
    anchors={}
    for file,h in read(ALIGN/'v318_original_grasp_events/verified.json')['sources'].items():
        assert sha(file)==h
        for r in read(file)['rows']:
            if r['episode'] in byep:
                s=byep[r['episode']]
                a,=[a for a in r['labels'] if a['lead']==16 and a['target']==s['target'] and a['current']==s['frame']]
                anchors[r['episode']]=a['world_point']
    scheduled=read(HERE/'clean_schedule.json')['windows']
    engine=ControlEnv(plan['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    engine.seed(0);engine.reset()
    rows=[];matched=0
    try:
        with RangeFile(plan['url'],byte_limit=256*1024**2) as stream,h5py.File(stream,'r') as h5:
            for ep,s in byep.items():
                ws=[w for w in scheduled if w['episode']==ep]
                assert len(ws)==3 and all(w['task']==task for w in ws)
                demo=h5['data'][s['raw_demo']]
                xml=demo.attrs['model_file']
                if isinstance(xml,bytes):xml=xml.decode()
                engine.reset_from_xml_string(probe.relocated(xml,(probe.mine.VENDOR/'libero/libero').resolve()))
                tracer=Trace(engine)
                idx=tracer.bodies[tracer.names.index(s['target'])]
                def measure(f):
                    current=engine.set_init_state(demo['states'][f+1])
                    actual=np.r_[current['robot0_eef_pos'],quat2axisangle(current['robot0_eef_quat'].copy()),current['robot0_gripper_qpos']]
                    stored=np.r_[demo['obs/ee_states'][f],demo['obs/gripper_states'][f]]
                    return qualified(actual,stored,plan['limits']),engine.sim.data.body_xpos[idx].copy(),stored
                ok,anchor,_=measure(s['frame'])
                assert ok
                np.testing.assert_allclose(anchor,anchors[ep],rtol=0,atol=1e-8)
                matched+=1
                for w in ws:
                    f=w['frame'];ok,xyz,pose=measure(f)
                    np.testing.assert_array_equal(pose.astype(np.float32),w['pose'])
                    path=demo['obs/ee_states'][f:f+9,:3]
                    np.testing.assert_allclose(path[-1],w['next_hand'],rtol=0,atol=1e-7)
                    rows.append(dict(task=task,episode=ep,block=w['block'],frame=f,split=w['split'],target=s['target'],
                                     registered=bool(ok),actual_xyz=xyz.tolist() if ok else None,hand_xyz=path.tolist()))
            used=stream.downloaded
    finally:
        engine.close()
    path=out/'registered.json'
    path.write_text(json.dumps(rows))
    proof=dict(anchors=matched,scheduled=len(rows),registered=sum(r['registered'] for r in rows),
               source=sha(HERE/'clean_schedule.json'),read_bytes=used,sha256=sha(path))
    (out/'completed.json').write_text(json.dumps(proof,indent=2))
    print(proof,flush=True)
if __name__=='__main__':collect(int(sys.argv[1]),Path(sys.argv[2]))
