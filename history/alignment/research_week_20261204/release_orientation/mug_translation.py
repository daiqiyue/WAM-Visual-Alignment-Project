"""Replicate one frozen transport correction across four repeated mug starts."""

import os
from pathlib import Path
import sys

import numpy as np
import torch

from v33.common import ROOT, sha, write
from v33.evaluate import array_hash
from v291_refresh_failure_physics.replay import VENDOR
from simulator_logging import prepare_simulator_logging
from research_week_20261204.grasp_handoff.model import read
from research_week_20261204.pre_release_geometry.control import load_events
from research_week_20261204.scene_registered_demo.run import choose, displacement
from research_week_20261204.scene_visual.validate import Trace, load
from research_week_20261204.placement_settle.control import rollout
from .measure import HERE, W, make_pose


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    out=HERE/f"mug_translation_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0,str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv

    plan=W/'grasp_aware_retrieval/direct_plan_7573692/plan.json'
    known=HERE/'mug_followup_7576037/verified.json'
    old=read(known)
    ids={r['case'] for r in old['rows']}
    rows_old={r['case']:r for r in old['rows']}
    cases=[r for r in read(plan)['cases'] if r['case']['case_id'] in ids]
    assert len(cases)==4 and all(r['bank_task']==0 for r in cases)
    bank=W/'placement_settle/bank_7574216'
    proof=read(bank/'verified.json')
    assert sha(bank/'medians.json')==proof['medians']
    center=read(bank/'medians.json')['0']
    _,library=load(0)
    all_events=load_events(0)
    vendor=VENDOR/'libero/libero'
    samples=[]
    for item in cases:
        c=item['case']
        cid=c['case_id']
        saved=Path(item['base'])
        r=read(saved)
        for fn,field in [('initial_sim_state.npy','initial'),('metadata.json','metadata'),('actions.npy','actions')]:
            assert sha(saved.parent/fn)==r[field]
        raw=read(saved.parent/'raw_initial_state_guard.json')
        archived=np.load(saved.parent/'actions.npy')
        expected=np.load(saved.parent/'initial_sim_state.npy')
        task=c['spec']['base_task_name']
        file=vendor/'init_files/libero_10'/f'{task}.pruned_init'
        initial=torch.load(file,map_location='cpu',weights_only=False)[c['spec']['init_state_id']]
        assert array_hash(np.asarray(initial,dtype=np.float64))==raw['canonical_float64_sha256']
        assert sha(c['canonical_start_reference'])==c['canonical_reference_sha256']
        guard=read(c['canonical_start_reference'])
        points=np.asarray(r['scene_xyz'])

        def pose(o):
            return make_pose(o).astype(np.float32)

        for arm in ('base','nominal','oracle3d'):
            env=ControlEnv(str(vendor/'bddl_files/libero_10'/f'{task}.bddl'),has_renderer=False,
                           has_offscreen_renderer=False,use_camera_obs=False)
            try:
                seed=c['spec']['policy_seed']
                np.random.seed(seed)
                torch.manual_seed(seed)
                env.seed(seed)
                env.reset()
                env.set_init_state(initial)
                for _ in range(10):
                    obs,_,_,_=env.step([0,0,0,0,0,0,-1])
                np.testing.assert_allclose(env.get_sim_state(),expected,atol=1e-10,rtol=0)
                start=pose(obs)
                assert array_hash(start)==guard['proprio_sha256']
                donor=choose(library,start.astype(float),points)
                assert donor['e']==r['source']==rows_old[cid]['donor']
                x=donor['pose'][:,:3]
                shift=displacement(x,np.vstack([x[0],donor['points']]),np.vstack([start.astype(float)[:3],points]))
                reg=[e for e in all_events[str(donor['e'])] if e['subject']=='porcelain_mug_1']
                e,=reg
                assert e['release']-1==rows_old[cid]['release']
                actions,success,events,goals=rollout(env,obs,pose,donor,shift,reg,center,Trace,arm)
            finally:
                env.close()
            if arm=='base':
                np.testing.assert_array_equal(actions,archived[:len(actions)])
            else:
                k=rows_old[cid]['release']
                np.testing.assert_array_equal(actions[:k],archived[:k])
            assert len(events)==1 and next(iter(events.values()))['opened']
            sample=dict(case=cid,arm=arm,steps=len(actions),success=bool(success),goals=goals,releases=events,
                        action_sha=array_hash(actions))
            samples.append(sample)
            print(cid,arm,success,goals,flush=True)
    assert len(samples)==12
    write(out/'verified.json',dict(rows=samples,counts={a:sum(r['success'] for r in samples if r['arm']==a)
                                                     for a in ('base','nominal','oracle3d')},
          source_only_horizon=True,new_policy_rollouts=0,sources={str(f):sha(f) for f in
          (Path(__file__),HERE/'mug_translation_protocol.md',plan,known,bank/'medians.json')}))


if __name__=='__main__':
    run()
