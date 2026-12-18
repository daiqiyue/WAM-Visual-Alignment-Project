import json,os,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from research_week_20261204.acquisition_release.detector import rows
from v291_refresh_failure_physics import replay
from simulator_logging import prepare_simulator_logging
from .model import HERE,W,load_policy,read,sha

def measure(t,out,gripper_sensor=None):
    dest=out/f'task_{t}';dest.mkdir();prepare_simulator_logging(dest)
    sys.path.insert(0,str(replay.VENDOR));os.environ['LIBERO_CONFIG_PATH']=str(W.parents[1]/'phase1/configs/libero')
    root=replay.VENDOR/'libero/libero'
    targets={v['case']:v['target'] for v in rows(W/'initial_visual_grasp/results/paired_stages.csv') if v['arm']=='dino'}
    model=load_policy();records=[]
    for c in read(W/'motion_direct/lock.json')['cases']:
        if c['task_index']!=t:continue
        cid=c['case_id'];key=c['spec']['base_task_name']
        entry=dict(case=c,target=targets[cid],initial=str(root/'init_files/libero_10'/(key+'.pruned_init')),bddl=str(root/'bddl_files/libero_10'/(key+'.bddl')))
        p,=(W/'scene_retrieval_alignment').glob(f'direct_*/base/{cid}/verified.json')
        val=read(p);folder=p.parent
        assert sha(folder/'actions.npy')==val['actions'] and sha(folder/'metadata.json')==val['metadata']
        schedule=model['tables'][str(val['source'])];checks=[]
        class Observe(replay.Trace):
            def record(self,env,close):
                k=len(self.samples);super().record(env,close)
                ev=schedule.get(str(k))
                if not ev or not ev['eligible'] or k>=val['steps']:return
                fingers = (gripper_sensor(env) if gripper_sensor is not None else
                    np.asarray(env.sim.data.qpos[env.robots[0]._ref_gripper_joint_pos_indexes], dtype=np.float32))
                width=abs(float(fingers[0])-float(fingers[1]));threshold=.5*(model['floor']+ev['donor_open'])
                i=self.names.index(self.subject_bodies[ev['target']]);seq=self.samples[max(0,ev['contact']-16):];h=[s[1][i]==3 for s in seq]
                def held(q):return any(all(q[j:j+3]) for j in range(len(q)-2))
                checks.append(dict(k=k,target=ev['target'],live=width,threshold=threshold,narrow=width<threshold,
                    recent=held(h[-8:]),ever=held(h),other_held=[n for ix,n in enumerate(self.names) if i!=ix and held([s[1][ix]==3 for s in seq[-8:]])]))
        with TemporaryDirectory() as tmp,patch.object(replay,'Trace',Observe):
            f=Path(tmp)/'trace.json'
            result=replay.simulate(entry,dict(path=str(folder),score=bool(val['success']),steps=val['steps'],action_sha256=val['actions']),f)
            assert result['same_recorded_outcome']
            tr=read(f)
        missing=[g for g,ok in zip(tr['goals'],tr['samples'][-1][-1]) if not ok]
        records.append(dict(case=cid,category=c['category'],source=val['source'],checks=checks,base=val['success'],remaining=missing,actions=val['actions']))
    assert len(records)==4
    (dest/'records.json').write_text(json.dumps(records))
if __name__=='__main__':measure(int(sys.argv[1]),Path(sys.argv[2]))
