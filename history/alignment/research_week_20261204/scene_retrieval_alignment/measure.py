"""Measure the frozen visual retrieval on direct development starts after evaluation."""
import csv
import json
import os
import sys
from pathlib import Path
import numpy as np
from research_week_20261204.scene_visual.validate import load,labels,prepare_simulator_logging,read,sha,Trace
from research_week_20261204.scene_registered_demo.run import choose
from v33.evaluate import array_hash
from v291_refresh_failure_physics.replay import VENDOR

HERE=Path(__file__).resolve().parent

def run(out):
    import torch
    sys.path.insert(0,str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH']=str(HERE.parents[2]/'phase1/configs/libero')
    prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle
    prior=read(HERE/'results/verified.json')
    assert prior['rows']==sha(HERE/'results/cases.csv')
    protocol=read(HERE.parent/'motion_direct/lock.json')
    model=read(HERE.parent/'scene_visual/GPU_7557977/models.json')
    names_to_bank=read(HERE.parent/'motion_direct/clean_motion_weights.json')['instruction_map']
    cases=[];roles=[];root=VENDOR/'libero/libero'
    for case in protocol['cases']:
        cid=case['case_id'];task=case['task_index']
        source=Path(case['canonical_start_reference']);assert sha(source)==case['canonical_reference_sha256']
        bank_task=names_to_bank[read(source)['instruction']];s,bank=load(bank_task)
        base=case['spec']['base_task_name'];seed=case['spec']['policy_seed']
        sources={}
        for arm in ('base','rank','shuffled'):
            proof,=HERE.glob(f'direct_*/{arm}/{cid}/verified.json');sources[arm]=read(proof)
            assert sources[arm]['initial']==sha(proof.parent/'initial_sim_state.npy')
            assert sources[arm]['actions']==sha(proof.parent/'actions.npy')
        row=sources['base'];points=np.array(row['scene_xyz'])
        for other in sources.values():
            assert other['initial']==row['initial'] and other['scene_xyz']==row['scene_xyz']
        initial=torch.load(root/'init_files/libero_10'/(base+'.pruned_init'),map_location='cpu',weights_only=False)[case['spec']['init_state_id']]
        assert array_hash(np.array(initial,dtype=np.float64))==read(proof.parent/'raw_initial_state_guard.json')['canonical_float64_sha256']
        env=ControlEnv(str(root/'bddl_files/libero_10'/(base+'.bddl')),has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
        try:
            np.random.seed(seed);torch.manual_seed(seed);env.seed(seed);env.reset();env.set_init_state(initial)
            for _ in range(10):
                obs,_,_,_=env.step([0,0,0,0,0,0,-1])
            delta=np.abs(env.sim.get_state().flatten()-np.load(proof.parent/'initial_sim_state.npy')).max()
            assert delta<1e-10
            hand=np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']].astype(np.float32)
            assert array_hash(hand)==read(case['canonical_start_reference'])['proprio_sha256']
            names=sorted({a for p in Trace(env).goals for a in p[1:]})
            assert names==s['names']
            truth=np.stack([env.env.object_states_dict[n].get_geom_state()['pos'].copy() for n in names])
        finally:env.close()
        oracle=choose(bank,hand.astype(float),truth)['e']
        assert choose(bank,hand.astype(float),points)['e']==row['source']
        c=dict(case=cid,task=task,bank_task=bank_task,category=row['category'],oracle=oracle)
        for a,val in sources.items():
            c[a+'_agrees']=int(val['source']==oracle)
            c[a+'_changed']=int(val['source']!=row['source'])
            c[a+'_equal_actions']=int(val['actions']==row['actions'])
            c[a+'_success']=val['success']
        cases.append(c)
        for j,n in enumerate(names):
            m=model[str(bank_task)][j];assert n==m['name']
            roles.append(dict(case=cid,category=row['category'],task=task,role=n,fixed=int(m['fixed']),
                              error_cm=np.linalg.norm(truth[j]-points[j])*100,
                              prior_error_cm=np.linalg.norm(truth[j]-m['mean'])*100))
    for stem,records in [('cases',cases),('landmarks',roles)]:
        with (out/(stem+'.csv')).open('x') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    summary={}
    for cat in ('Clean','Light Conditions','Background Textures','Sensor Noise','OOD'):
        idx=lambda r: r['category']!='Clean' if cat=='OOD' else r['category']==cat
        q=[r for r in cases if idx(r)];p=[r for r in roles if idx(r) and not r['fixed']]
        summary[cat]=dict(cases=len(q),variable_landmarks=len(p),error_cm=np.mean([r['error_cm'] for r in p]),
            prior_error_cm=np.mean([r['prior_error_cm'] for r in p]),
            selection={a:dict(agree=sum(r[a+'_agrees'] for r in q),changed=sum(r[a+'_changed'] for r in q),
                              identical_actions=sum(r[a+'_equal_actions'] for r in q)) for a in ('base','rank','shuffled')})
    assert len(cases)==40
    (out/'verified.json').write_text(json.dumps(dict(summary=summary,cases=sha(out/'cases.csv'),landmarks=sha(out/'landmarks.csv'),
        scope='post-evaluation only; no teacher information was supplied to any action'),indent=2))
    print(summary)
if __name__=='__main__':run(Path(sys.argv[1]))
