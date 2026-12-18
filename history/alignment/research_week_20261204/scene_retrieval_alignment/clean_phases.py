"""Replay the ten already executed clean development cases for each policy."""
import json,os,sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from research_week_20261204.acquisition_release.detector import rows,sha,dump_rows
from research_week_20261204.acquisition_release.replay import event
from v291_refresh_failure_physics.replay import simulate,VENDOR
from simulator_logging import prepare_simulator_logging

HERE=Path(__file__).resolve().parent
W=HERE.parent

def read(path):return json.loads(Path(path).read_bytes())

def run(t,out):
    dest=out/f'task_{t}';dest.mkdir()
    sys.path.insert(0,str(VENDOR));os.environ['LIBERO_CONFIG_PATH']=str(W.parents[1]/'phase1/configs/libero')
    prepare_simulator_logging(dest)
    root=VENDOR/'libero/libero'
    cases=read(W/'motion_direct/lock.json')['cases']
    case,=[v for v in cases if v['category']=='Clean' and v['task_index']==t]
    cid=case['case_id'];base=case['spec']['base_task_name']
    native,=[v for v in read(W.parent/'v184_query_free_wrist_policy/development/summary.json')['rows'] if v['case_id']==cid and v['arm']=='query_free_wrist_alignment']
    previous,=[r for r in rows(W/'initial_visual_grasp/results/paired_stages.csv') if r['case']==cid and r['arm']=='dino']
    target=previous['target'];entry=dict(case=case,target=target,initial=str(root/'init_files/libero_10'/(base+'.pruned_init')),bddl=str(root/'bddl_files/libero_10'/(base+'.bddl')))
    pf,=HERE.glob(f'direct_*/base/{cid}/verified.json');v=read(pf)
    trials={'base':(pf.parent,v['actions'],v['metadata'],v['steps'],v['success']),
            'native':(Path(native['metadata']).parent,native['executed_action_array_sha256'],native['metadata_sha256'],native['steps'],native['success'])}
    records=[]
    for arm,(p,actions,meta,steps,success) in trials.items():
        assert sha(p/'initial_sim_state.npy')==v['initial'] and sha(p/'actions.npy')==actions and sha(p/'metadata.json')==meta
        with TemporaryDirectory() as tmp:
            f=Path(tmp)/'trace.json';info=simulate(entry,dict(path=str(p),score=bool(success),steps=steps,action_sha256=actions),f);trace=read(f)
        assert info['same_recorded_outcome']
        obs=trace['samples'];h=min(v['horizon'],steps);goal=np.asarray([o[-1] for o in obs],dtype=bool)
        ind,=[i for i,g in enumerate(trace['goals']) if g[1]==target and g[0].lower() in ('on','in')]
        first=goal[:,ind];events={}
        for j,n in enumerate(trace['subjects']):
            if trace['movable'][j]:events[n]=event([s[1][j] for s in obs],[s[2][j] for s in obs])[1]
        assert bool(goal[-1].all())==bool(success)
        records.append(dict(task=t,case=cid,arm=arm,source=v['source'],success=int(success),steps=steps,matched_horizon=v['horizon'],
                            actions=actions,first_object=target,first_grasp=events[target],first_placement_ever=int(first.any()),
                            first_placement_at_horizon=int(first[h]),first_placement_at_end=int(first[-1]),
                            missing_at_horizon=json.dumps([g for g,ok in zip(trace['goals'],goal[h]) if not ok]),
                            missing_at_end=json.dumps([g for g,ok in zip(trace['goals'],goal[-1]) if not ok]),grasps=json.dumps(events)))
    dump_rows(dest/'cases.csv',records)
if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
