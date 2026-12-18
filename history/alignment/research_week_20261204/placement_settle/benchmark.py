"""Verify three-dimensional settled placement on the ten exact clean benchmark starts."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from v291_refresh_failure_physics.replay import VENDOR
from v33.evaluate import array_hash
from simulator_logging import prepare_simulator_logging
from research_week_20261204.scene_registered_demo.run import choose, displacement
from research_week_20261204.scene_visual.validate import Trace, load
from research_week_20261204.pre_release_geometry.control import load_events
from research_week_20261204.grasp_handoff.model import read, sha
from .control import rollout

HERE=Path(__file__).resolve().parent
W=HERE.parent
ROOT=W.parents[1]


def run(out,bank):
    prepare_simulator_logging(out)
    path=W/'grasp_aware_retrieval/direct_plan_7573692/plan.json'
    cases=[i for i in read(path)['cases'] if i['case']['category']=='Clean']
    assert len(cases)==10
    proof=read(bank/'verified.json')
    assert sha(bank/'medians.json')==proof['medians'] and sha(HERE/'protocol.md')==proof['protocol']
    centers=read(bank/'medians.json')
    sys.path.insert(0,str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle
    root=VENDOR/'libero/libero'

    def pose(obs):
        return np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),
                     obs['robot0_gripper_qpos']].astype(np.float32)

    results=[]
    for i in cases:
        c=i['case']
        cid=c['case_id']
        p=Path(i['base'])
        gold=read(p)
        for n in ('actions','initial','metadata'):
            file={'initial':'initial_sim_state.npy','actions':'actions.npy','metadata':'metadata.json'}[n]
            assert sha(p.parent/file)==gold[n]
        old=np.load(p.parent/'actions.npy')
        old_state=np.load(p.parent/'initial_sim_state.npy')
        pts=np.asarray(gold['scene_xyz'])
        t=i['bank_task']
        _,lib=load(t)
        events=load_events(t)
        name=c['spec']['base_task_name']
        init=root/'init_files/libero_10'/(name+'.pruned_init')
        initial=torch.load(init,map_location='cpu',weights_only=False)[c['spec']['init_state_id']]
        assert array_hash(np.asarray(initial,dtype=np.float64))==read(p.parent/'raw_initial_state_guard.json')['canonical_float64_sha256']
        assert sha(c['canonical_start_reference'])==c['canonical_reference_sha256']
        bddl=root/'bddl_files/libero_10'/(name+'.bddl')
        for arm in ('base','nominal','oracle3d'):
            if arm!='base' and not ref['events']:
                result=ref
                reused=True
            else:
                seed=c['spec']['policy_seed']
                np.random.seed(seed)
                torch.manual_seed(seed)
                env=ControlEnv(str(bddl),has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
                try:
                    env.seed(seed)
                    env.reset()
                    env.set_init_state(initial)
                    for _ in range(10):
                        obs,_,_,_=env.step([0,0,0,0,0,0,-1])
                    np.testing.assert_allclose(env.get_sim_state(),old_state,atol=1e-10,rtol=0)
                    live=pose(obs)
                    assert array_hash(live)==read(c['canonical_start_reference'])['proprio_sha256']
                    start=live.astype(float)
                    donor=choose(lib,start,pts)
                    assert donor['e']==gold['source']
                    h=donor['pose'][:,:3]
                    warp=displacement(h,np.vstack([h[0],donor['points']]),np.vstack([start[:3],pts]))
                    cmd,ok,ev,goals=rollout(env,obs,pose,donor,warp,events.get(str(donor['e']),[]),centers[str(t)],Trace,arm)
                finally:
                    env.close()
                result=dict(success=ok,steps=len(cmd),events=ev,goals=goals)
                if arm=='base':
                    assert len(cmd)<=len(old)
                    np.testing.assert_array_equal(cmd,old[:len(cmd)])
                    ref=result
                elif ev:
                    k=min(v['physical_step'] for v in ev.values())
                    np.testing.assert_array_equal(cmd[:k],old[:k])
                reused=False
            row=dict(case=cid,arm=arm,donor=gold['source'],reuse=reused,source_only_horizon=True,**result)
            results.append(row)
            print(cid,arm,result['success'],result['goals'],flush=True)
    assert len(results)==30
    (out/'verified.json').write_text(json.dumps(dict(rows=results,n=10,protocol=sha(HERE/'benchmark_protocol.md')),indent=2)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
