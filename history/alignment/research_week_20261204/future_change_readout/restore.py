"""Replay saved held-out and training inputs through the teacher-free deployment class."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pyarrow.parquet as pq
import torch
from research_week_20261204.final_wrist_alignment.deploy import FrozenActor,physical
from research_week_20261204.local_grasp_likelihood.run import live_allocation
from wrappers.models import CurrentObservation
from .extract import HERE,ROOT,frames
from .fit import read,sha
from .model import ARMS,inputs,command
from .policy import Readout

@torch.no_grad()
def main():
    job=live_allocation()['JobId']
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    fit=read(HERE/'results/completed.json')
    path=HERE/'results/weights.npz'
    assert sha(path)==fit['weights'] and fit['model']==sha(HERE/'model.py')
    split=read(ROOT/'dataset_split_v3.json')
    base=ROOT/'phase1/assets'/split['repo_id']
    names={r['instruction']:r['task_index'] for r in split['episodes'] if r['split']=='train'}
    entries={r['episode_index']:r for r in split['episodes']}
    tables=[]
    for file,h in fit['sources'].items():
        assert sha(file)==h
        with np.load(file) as z:tables.append(dict(z))
    bank={k:np.concatenate([a[k] for a in tables]) for k in tables[0]}
    out=HERE/('restore_'+job);out.mkdir()
    rows=[]
    with TemporaryDirectory() as tmp:
        actor=FrozenActor(Path(tmp)/'runtime')
        arms={a:Readout(actor.rt,path,a,names) for a in ARMS}
        for task in range(10):
            for training in (True,False):
                mask=(bank['task']==task)&(bank['train']==training)
                eid=int(bank['episode'][mask].min())
                indices=np.flatnonzero(mask&(bank['episode']==eid))
                record=entries[eid]
                stem=f'episode_{eid:06d}'
                views=[frames(base/'videos/chunk-000'/('observation.images.'+v)/(stem+'.mp4')) for v in ('image','wrist_image')]
                states=np.stack(pq.read_table(base/'data/chunk-000'/(stem+'.parquet'),columns=['observation.state'])['observation.state'].to_pylist()).astype(np.float32)
                for i in (indices[0],indices[len(indices)//2]):
                    f=int(bank['frame'][i]);seed=7+f//8
                    ob=CurrentObservation(views[0][f],views[1][f],states[f],record['instruction'])
                    np.testing.assert_array_equal(ob.proprio,bank['pose'][i])
                    old_input=inputs(np.array([task]),bank['pose'][i:i+1],bank['native'][i:i+1],bank['input'][i:i+1])
                    original=actor.rt.predict_action(ob,seed)
                    for label,arm in arms.items():
                        actual,anchor=arm.predict(ob,seed)
                        np.testing.assert_array_equal(anchor,original)
                        expected,_=command(arm.weights,old_input,bank['native'][i:i+1])
                        expected=physical(expected[0],actor.rt.adapter.stats)
                        np.testing.assert_allclose(expected[:,:6],actual[:,:6],atol=1e-7,rtol=0)
                        np.testing.assert_array_equal(expected[:,6],actual[:,6])
                        rows.append(dict(episode=eid,frame=f,task=task,arm=label,train=training,max_difference=float(np.abs(actual-expected).max())))
        actor.verify()
        assert actor.rt.teacher is None
    assert len(rows)==120
    (out/'completed.json').write_text(json.dumps(dict(weights=fit['weights'],teacher_loaded=False,rows=rows,job=job,
                  code=sha(HERE/'policy.py'),restore=sha(__file__),new_rollouts=0),indent=2))
    print('verified',len(rows),'actual teacher-free policy calls',flush=True)
if __name__=='__main__':main()
