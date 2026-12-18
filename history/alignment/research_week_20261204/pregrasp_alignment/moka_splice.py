"""Test physical composition of already observed complementary OOD controls."""

import csv
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch

from v33.common import ROOT, sha, write
from v33.evaluate import array_hash
from v227_clean_metric_geometry.depth import read
from v291_refresh_failure_physics.replay import VENDOR
from research_week_20261204.scene_visual.validate import Trace, load, prepare_simulator_logging
from research_week_20261204.scene_visual.commands import commands
from research_week_20261204.scene_registered_demo.run import displacement
from research_week_20261204.fixture_retarget.moka_compose import cuts
from .anchors import HERE, W


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    folder=HERE/f"moka_splice_{os.environ['SLURM_JOB_ID']}"
    folder.mkdir()
    prepare_simulator_logging(folder)
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(VENDOR))
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    def wrist(obs):
        return np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),
                     obs['robot0_gripper_qpos']].astype(np.float32)

    cid='plus_t08_c2_v0_i07'
    plan=W/'grasp_aware_retrieval/direct_plan_7573692/plan.json'
    r,=(v for v in read(plan)['cases'] if v['case']['case_id']==cid)
    c=r['case']
    evidence=W/'grasp_aware_retrieval/direct_results/paired_cases.csv'
    with evidence.open(newline='') as f:
        table,=(row for row in csv.DictReader(f) if row['case']==cid)
    previous={a:Path(p) for a,p in (('base',r['base']),('relative',table['relation_proof']))}
    base,relative=(read(p) for p in previous.values())
    assert base['initial']==relative['initial'] and not base['success'] and not relative['success']
    sources=dict(base=base['source'],relative=relative['donor'])
    assert sources=={'base':51,'relative':86}
    arms={}
    for arm, proof in previous.items():
        value=read(proof)
        assert sha(proof.parent/'actions.npy')==value['actions']
        assert sha(proof.parent/'metadata.json')==value['metadata']
        arms[arm]=np.load(proof.parent/'actions.npy')
    selected=read(previous['base'])
    estimated=np.array(selected['scene_xyz'])
    bank_task=r['bank_task']
    assert bank_task==6
    lib,train=load(bank_task)
    phases=cuts(W/'fixture_retarget/moka_terminal_7574978/verified.json',lib['train_ids'])
    donors={x['e']:x for x in train}
    active=np.array([lib['names'].index('moka_pot_1'),lib['names'].index('flat_stove_1_cook_region')])
    name=c['spec']['base_task_name']
    d=VENDOR/'libero/libero'
    initial=torch.load(d/'init_files/libero_10'/f'{name}.pruned_init',map_location='cpu',weights_only=False)[c['spec']['init_state_id']]
    expected=np.load(previous['base'].parent/'initial_sim_state.npy')
    start_ref=read(c['canonical_start_reference'])
    assert sha(c['canonical_start_reference'])==c['canonical_reference_sha256']
    assert array_hash(np.asarray(initial,dtype=np.float64))==read(previous['base'].parent/'raw_initial_state_guard.json')['canonical_float64_sha256']
    results=[]
    for first, last in [('base',None),('relative',None),('base','base'),('relative','relative'),
                        ('relative','base'),('base','relative')]:
        random.seed(7)
        np.random.seed(7)
        torch.manual_seed(7)
        env=ControlEnv(str(d/'bddl_files/libero_10'/f'{name}.bddl'),has_renderer=False,
                       has_offscreen_renderer=False,use_camera_obs=False)
        try:
            env.seed(7)
            env.reset()
            env.set_init_state(initial)
            for _ in range(10):
                obs,_,_,_=env.step([0,0,0,0,0,0,-1])
            np.testing.assert_allclose(env.get_sim_state(),expected,atol=1e-10,rtol=0)
            assert array_hash(wrist(obs))==start_ref['proprio_sha256']
            trace=Trace(env)
            trace.record(env,None)
            source=sources[first]
            stop=phases[source] if last is not None else len(donors[source]['cmd'])
            for action in arms[first][:stop]:
                obs,_,done,_=env.step(action.tolist())
                trace.record(env,bool(action[6]>0))
                assert not done and not env.check_success()
            switch={ '/'.join(p):bool(v) for p,v in zip(trace.goals,trace.samples[-1][-1],strict=True)}
            if last is not None:
                donor=donors[sources[last]]
                k=phases[donor['e']]
                x=donor['pose'][:,:3]
                warp=displacement(x,np.vstack([x[k],donor['points'][active]]),
                                  np.vstack([wrist(obs)[:3],estimated[active]]))
                for k in range(k,len(donor['cmd'])):
                    if k%8==0:
                        batch=commands(donor,warp,wrist(obs),k)
                        batch[:,6]=np.where(batch[:,6]<.5,1,-1)
                    action=batch[k%8]
                    obs,_,done,_=env.step(action.tolist())
                    trace.record(env,bool(action[6]>0))
                    if done or env.check_success() or len(trace.samples)==521:
                        break
            result=dict(prefix=first,suffix=last,steps=len(trace.samples)-1,source_cut=stop,
                        goals_at_cut=switch, success=bool(env.check_success()),
                        goals={ '/'.join(g): bool(flag) for g,flag in zip(trace.goals,trace.samples[-1][-1],strict=True)})
            print(result,flush=True)
            results.append(result)
        finally:
            env.close()
    assert len(results)==6 and sum(v['suffix'] is None for v in results)==2
    write(folder/'verified.json',dict(case=cid,conditions=results,new_scored_rollouts=0,
          protocol=sha(HERE/'moka_splice_protocol.md'),known_outcomes_used_for_diagnostic=True,
          evidence={str(f):sha(f) for f in (plan,evidence,*previous.values())}))


if __name__=='__main__':
    run()
