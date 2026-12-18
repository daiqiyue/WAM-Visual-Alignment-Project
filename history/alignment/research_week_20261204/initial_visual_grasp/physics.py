"""Measure location error and first target acquisition on the actual direct trajectories."""
import json,os,sys
from pathlib import Path

import numpy as np
import torch

from research_week_20261204.acquisition_release.replay import event
from research_week_20261204.acquisition_release.detector import rows,dump_rows,sha
from v243_target_approach import replay
from v149_background_contact_replay.replay import Trace,touching
from v33.evaluate import array_hash
from simulator_logging import prepare_simulator_logging
from .fit import HERE,W

def read(f):return json.loads(Path(f).read_bytes())

def run(task,out):
    dest=out/f'task_{task}';dest.mkdir()
    sys.path.insert(0,str(replay.VENDOR));os.environ['LIBERO_CONFIG_PATH']=str(W.parent.parent/'phase1/configs/libero')
    prepare_simulator_logging(dest)
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle
    assets=replay.VENDOR/'libero/libero'
    cases=[c for c in read(W/'motion_direct/lock.json')['cases'] if c['task_index']==task]
    refs={r['case_id']:r for r in read(W.parent/'v184_query_free_wrist_policy/development/summary.json')['rows'] if r['arm']=='query_free_wrist_alignment'}
    names=read(W/'motion_direct/clean_motion_weights.json')['instruction_map']
    targets=read(W.parent/'v320_contact_lead_visual_probe/plan.json')['tasks']
    table=[]
    for c in cases:
        cid=c['case_id'];spec=c['spec'];ref=refs[cid]
        first=read(Path(ref['metadata']).parent/'first_input.json')
        tid=names[first['instruction']];goal,={r['target'] for r in targets[str(tid)]['samples'] if r['split']=='train'}
        source=W/'initial_object_approach/CPU_7556508'/f'task_{tid}'/'library.npz'
        assert sha(source)==read(source.parent/'verified.json')['bank']
        for arm in ('prior','dino','dino_shuffled'):
            f,=HERE.glob(f'direct_*/{arm}/{cid}/verified.json');r=read(f);folder=f.parent
            assert sha(folder/'actions.npy')==r['actions'] and sha(folder/'metadata.json')==r['metadata']
            with np.load(source) as bank:
                horizon=len(bank[f"e{r['source']}_cmd"]);assert horizon==r['horizon']
            actions=np.load(folder/'actions.npy');assert len(actions)==r['steps']
            state=torch.load(assets/'init_files/libero_10'/(spec['base_task_name']+'.pruned_init'),weights_only=False,map_location='cpu')[spec['init_state_id']]
            assert array_hash(np.asarray(state,dtype=np.float64))==read(folder/'raw_initial_state_guard.json')['canonical_float64_sha256']
            env=ControlEnv(str(assets/'bddl_files/libero_10'/(spec['base_task_name']+'.bddl')),has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
            try:
                env.seed(7);env.reset();env.set_init_state(state)
                for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
                np.testing.assert_allclose(env.sim.get_state().flatten(),np.load(folder/'initial_sim_state.npy'),atol=1e-10,rtol=0)
                pose=np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']].astype(np.float32)
                assert array_hash(pose)==first['proprio_sha256']
                trace=Trace(env);ix=trace.names.index(goal);positions=[];codes=[]
                for k in range(len(actions)+1):
                    d=env.sim.data;pairs=[(d.contact[i].geom1,d.contact[i].geom2) for i in range(d.ncon)]
                    codes.append(touching(pairs,*trace.finger_geoms,[trace.targets[ix]])[0]);positions.append(d.body_xpos[trace.bodies[ix]].copy())
                    if k==len(actions):break
                    _,_,done,_=env.step(actions[k].tolist());success=bool(env.check_success())
                    if k+1<len(actions):assert not (success or done)
                assert int(success)==r['success'] and (done or success or len(actions)==520)
                early=event(codes[:horizon+1],positions[:horizon+1])[1];first_contact=event(codes,positions)[1]
                table.append(dict(case=cid,task=task,category=c['category'],arm=arm,target=goal,success=int(success),
                    source=r['source'],horizon=horizon,steps=len(actions),confirmed=first_contact,
                    by_handoff=int(early is not None),ever=int(first_contact is not None),
                    cm=100*np.linalg.norm(np.asarray(r['target_xyz'])-positions[0]),
                    target_xyz=positions[0].tolist(),initial=r['initial'],predicted_xyz=r['target_xyz'],actions=r['actions']))
            finally:env.close()
    assert len(table)==12;dump_rows(dest/'cases.csv',table)

def report(out):
    rr=[r for t in range(10) for r in rows(out/f'task_{t}/cases.csv')]
    assert len(rr)==len({(r['case'],r['arm']) for r in rr})==120
    stats={}
    for a in ('prior','dino_shuffled','dino'):
        stats[a]={}
        for c in ('Clean','Light Conditions','Background Textures','Sensor Noise','OOD'):
            group=[r for r in rr if r['arm']==a and (r['category']!='Clean' if c=='OOD' else r['category']==c)]
            stats[a][c]=dict(n=len(group),mean_cm=float(np.mean([float(r['cm']) for r in group])),within2=sum(float(r['cm'])<=2 for r in group),
                    acquired_before_handoff=sum(int(r['by_handoff']) for r in group),ever=sum(int(r['ever']) for r in group),
                    success=sum(int(r['success']) for r in group))
    for cid in set(r['case'] for r in rr):assert len({(r['initial'],r['target_xyz']) for r in rr if r['case']==cid})==1
    dump_rows(out/'cases.csv',rr);(out/'verified.json').write_text(json.dumps(dict(metrics=stats,rows=sha(out/'cases.csv')),indent=2))
    print({a:s['OOD'] for a,s in stats.items()})
if __name__=='__main__':
    if sys.argv[1]=='report':report(Path(sys.argv[2]))
    else:run(int(sys.argv[1]),Path(sys.argv[2]))
