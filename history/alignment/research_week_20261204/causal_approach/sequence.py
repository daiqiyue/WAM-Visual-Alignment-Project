"""Recover replan-time proprioception from the exact original clean observation timeline."""
import json
import os
import sys
from pathlib import Path
import h5py
import numpy as np
from research_week_20261204.contact_pose_reference.run import RangeFile,read,sha

HERE=Path(__file__).resolve().parent
ALIGN=HERE.parents[1]

def collect(task,out):
    d=ALIGN/'v320_contact_lead_visual_probe';plan=read(d/'plan.json')['tasks'][str(task)]
    data,=d.glob(f'CPU_*_t{task}/completed.json');p=read(data);archive=Path(p['archive'])
    assert sha(archive)==p['archive_sha256']
    with np.load(archive,allow_pickle=False) as a:check=a['states']
    prev=HERE.parent/'contact_pose_reference'/f'CPU_7550588_t{task}'
    assert sha(prev/'labels.json')==read(prev/'completed.json')['labels']
    times={r['episode']:r for r in read(prev/'labels.json')}
    result=[]
    with RangeFile(plan['url'],byte_limit=140*1024**2) as stream,h5py.File(stream,'r') as file:
        for s,known in zip(plan['samples'],check,strict=True):
            labels=times[s['episode']];f=s['frame']
            assert labels['frame']==f and labels['contact']==f+16 and labels['split']==s['split']
            group=file['data'][s['raw_demo']]
            states=np.c_[group['obs/ee_states'][:],group['obs/gripper_states'][:]].astype(np.float32)
            np.testing.assert_array_equal(states[f],known)
            np.testing.assert_allclose(states[f+16,:3],labels['hand_at_contact'],rtol=0,atol=1e-7)
            assert np.isfinite(states).all()
            result.append(dict(task=task,episode=s['episode'],raw_demo=s['raw_demo'],split=s['split'],contact=f+16,
                               steps=len(states),observations=states[::8].tolist()))
        byte_count=stream.downloaded
    file=out/f'task_{task}.json';file.write_text(json.dumps(result))
    (out/f'receipt_{task}.json').write_text(json.dumps(dict(task=task,episodes=len(result),sha256=sha(file),fetched_bytes=byte_count,
                                                             original_plan_sha256=sha(d/'plan.json')),indent=2))
    print('verified',task,len(result),flush=True)

if __name__=='__main__':
    collect(int(sys.argv[1]),Path(sys.argv[2]))
