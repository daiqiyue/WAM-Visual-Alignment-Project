import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from research_week_20261204.acquisition_release.detector import rows,sha,dump_rows
from research_week_20261204.acquisition_release.replay import event
from v291_refresh_failure_physics.replay import simulate,VENDOR
from simulator_logging import prepare_simulator_logging

HERE=Path(__file__).resolve().parent
W=HERE.parent
SRC=W/'initial_visual_grasp'
def read(path):
    return json.loads(Path(path).read_bytes())

def run(task,out):
    dest=out/f'task_{task}';dest.mkdir()
    sys.path.insert(0,str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH']=str(W.parents[1]/'phase1/configs/libero')
    prepare_simulator_logging(dest)
    root=VENDOR/'libero/libero'
    anchors={r['case_id']:r for r in read(W.parent/'v184_query_free_wrist_policy/development/summary.json')['rows'] if r['arm']=='query_free_wrist_alignment'}
    previous={r['case']:r for r in rows(SRC/'results/paired_stages.csv') if r['arm']=='dino'}
    registration={r['case_id']:r for r in read(W/'motion_direct/lock.json')['cases'] if r['task_index']==task}
    assert len(registration)==4
    table=[]
    for cid,c in registration.items():
        old=previous[cid];n=anchors[cid]; base=c['spec']['base_task_name']
        entry=dict(case=c,target=old['target'],initial=str(root/'init_files/libero_10'/(base+'.pruned_init')),bddl=str(root/'bddl_files/libero_10'/(base+'.bddl')))
        f,=SRC.glob(f'direct_*/dino/{cid}/verified.json')
        d=read(f);assert d['initial']==old['initial']
        for arm,folder,actions,meta,success,num in (
                ('dino',f.parent,d['actions'],d['metadata'],d['success'],d['steps']),
                ('native',Path(n['metadata']).parent,n['executed_action_array_sha256'],n['metadata_sha256'],n['success'],n['steps'])):
            assert sha(folder/'actions.npy')==actions and sha(folder/'metadata.json')==meta and sha(folder/'initial_sim_state.npy')==d['initial']
            with TemporaryDirectory() as tmp:
                tracefile=Path(tmp)/'replay.json'
                info=simulate(entry,dict(path=str(folder),score=bool(success),steps=num,action_sha256=actions),tracefile)
                trace=read(tracefile)
            ss=trace['samples'];assert len(ss)==num+1 and info['same_recorded_outcome']
            g=np.array([s[-1] for s in ss],dtype=bool)
            assert bool(g[-1].all())==bool(success)
            names=trace['subjects'];first_object=entry['target']
            first_idx,=[i for i,p in enumerate(trace['goals']) if p[1]==first_object and p[0].lower() in ('on','in')]
            first= g[:,first_idx]; states={};objects={}
            horizon=min(d['horizon'],num)
            for i,p in enumerate(trace['goals']):
                col=g[:,i];hits=np.flatnonzero(col)
                states[' '.join(p)]=dict(first=int(hits[0]) if len(hits) else None,last=int(hits[-1]) if len(hits) else None,
                                         at_handoff=bool(col[horizon]),at_end=bool(col[-1]))
            for i,name in enumerate(names):
                if not trace['movable'][i]:continue
                contact=[s[1][i] for s in ss];pos=[s[2][i] for s in ss]
                objects[name]=event(contact,pos)[1]
            confirmed=objects[first_object]
            if arm=='dino':assert (confirmed is not None)==bool(int(old['ever']))
            else:assert (confirmed is not None)==bool(int(old['native_ever']))
            table.append(dict(case=cid,category=c['category'],task=task,arm=arm,success=int(success),steps=num,target=first_object,
                    first_placement=' '.join(trace['goals'][first_idx]),first_placement_ever=int(first.any()),first_placement_final=int(first[-1]),
                    first_grasp=confirmed,matched_handoff=horizon,placement_at_handoff=int(first[horizon]),actions=actions,
                    predicates=json.dumps(states),objects=json.dumps(objects)))
    dump_rows(dest/'cases.csv',table)
if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
