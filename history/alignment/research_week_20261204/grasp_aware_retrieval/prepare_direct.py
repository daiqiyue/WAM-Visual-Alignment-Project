"""Determine which fully matched developmental transfers require new actions."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from research_week_20261204.scene_visual.validate import load, prepare_simulator_logging
from research_week_20261204.scene_registered_demo.run import choose
from v291_refresh_failure_physics.replay import VENDOR
from v33.evaluate import array_hash
from .relation import placement_roles, compare_roles
from .selection import HERE, read, sha

W = HERE.parent
ALIGN = W.parent
ROOT = ALIGN.parent
ARCHIVE = W/'scene_retrieval_alignment'
ARMS = ('source_only','relation')


def geometry_scores(bank, hand, points):
    from scipy.spatial.transform import Rotation
    target_rel = points-hand[:3]
    q = Rotation.from_rotvec(hand[3:6])
    return {b['e']:float(np.square(target_rel-(b['points']-b['pose'][0,:3])).sum(1).mean()
            +(.1*(q*Rotation.from_rotvec(b['pose'][0,3:6]).inv()).magnitude())**2) for b in bank}


def run(out, qualified):
    assert read(qualified)['eligible_for_development']
    prepare_simulator_logging(out)
    sys.path.insert(0,str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    cases_path = W/'motion_direct/lock.json'
    contract = read(cases_path)
    tasks = read(W/'motion_direct/clean_motion_weights.json')['instruction_map']
    bank = {t:load(t) for t in range(10)}
    root = VENDOR/'libero/libero'
    inputs = [HERE/'direct_protocol.md',Path(__file__),HERE/'relation.py',cases_path,qualified,
              W/'motion_direct/clean_motion_weights.json',ARCHIVE/'development_lock.json']
    output = []
    for c in contract['cases']:
        cid = c['case_id']
        canonical = Path(c['canonical_start_reference'])
        assert sha(canonical)==c['canonical_reference_sha256']
        original = read(canonical)
        t = tasks[original['instruction']]
        split, donors = bank[t]
        old = {}
        for arm in ('base','rank','shuffled'):
            guard, = ARCHIVE.glob(f'direct_*/{arm}/{cid}/verified.json')
            row = read(guard)
            # All three historical arms share the same hand warp after selecting the donor.
            assert sha(guard.parent/'initial_sim_state.npy')==row['initial']
            assert sha(guard.parent/'actions.npy')==row['actions']
            assert sha(guard.parent/'metadata.json')==row['metadata']
            if 'base' in old:
                assert row['initial']==old['base'][1]['initial'] and row['scene_xyz']==old['base'][1]['scene_xyz']
            old[arm] = (guard,row)
        gold_file,gold = old['base']
        points = np.asarray(gold['scene_xyz'])
        name = c['spec']['base_task_name']
        bddl = root/'bddl_files/libero_10'/(name+'.bddl')
        init = root/'init_files/libero_10'/(name+'.pruned_init')
        initial = torch.load(init,map_location='cpu',weights_only=False)[c['spec']['init_state_id']]
        raw = read(gold_file.parent/'raw_initial_state_guard.json')['canonical_float64_sha256']
        assert array_hash(np.asarray(initial,dtype=np.float64))==raw
        env = ControlEnv(str(bddl),has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
        try:
            seed = c['spec']['policy_seed']
            assert seed==7
            np.random.seed(seed)
            torch.manual_seed(seed)
            env.seed(seed);env.reset();env.set_init_state(initial)
            for _ in range(10):
                obs,_,_,_=env.step([0,0,0,0,0,0,-1])
            state = env.get_sim_state()
            np.testing.assert_allclose(state,np.load(gold_file.parent/'initial_sim_state.npy'),atol=1e-10,rtol=0)
            hand = np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),
                         obs['robot0_gripper_qpos']].astype(np.float32)
            assert array_hash(hand)==original['proprio_sha256']
        finally:
            env.close()
        roles = placement_roles(bddl,split['names'])
        scores = geometry_scores(donors,hand.astype(float),points)
        assert min(scores,key=scores.get)==choose(donors,hand.astype(float),points)['e']==gold['source']
        candidates = compare_roles(donors,points,scores,roles)
        choices = {a:min(candidates,key=lambda r:r[a])['source'] for a in ARMS}
        reused = {}
        for a,row in old.values():
            donor = str(row['source'])
            if donor in reused:
                assert read(reused[donor])['actions']==row['actions']
            reused.setdefault(donor,str(a))
        inputs.extend([canonical,bddl,init,*[p for p,_ in old.values()]])
        output.append(dict(case=c,bank_task=t,roles=roles,choices=choices,known=reused,
                           run=sorted(set(choices.values())-set(map(int,reused))),base=str(gold_file)))
    assert len(output)==40
    plan = dict(cases=output,protocol=sha(HERE/'direct_protocol.md'),sources={str(p):sha(p) for p in inputs})
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    counts = {k:sum(len(r['run']) for r in output if r['case']['category']==k)
              for k in sorted({r['case']['category'] for r in output})}
    print('unseen donor transfers requiring actual rollout',counts,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
