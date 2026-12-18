"""Read the physical layout distances of donor choices on archived starts."""

import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from simulator_logging import prepare_simulator_logging
from v291_refresh_failure_physics.replay import ROOT, VENDOR, array_hash

from research_week_20261204.scene_visual.validate import load
from .full_panel import HERE, LOCK, W, read, sha, write


def starts(cases):
    import torch
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    result, banks = {}, {}
    root = VENDOR/'libero/libero'
    map_task = read(W/'motion_direct/clean_motion_weights.json')['instruction_map']
    for case in cases:
        if case['suite']!='clean':
            continue
        src = case['reference']
        prior = Path(src['metadata']).parent
        instruction = read(prior/'first_input.json')['instruction']
        task = map_task[instruction]
        key = case['task_index'],case['spec']['init_state_id']
        if task not in banks:
            proof, archive = load(task)
            banks[task] = ({e['e']:e for e in archive},proof['names'])
        demos, names = banks[task]
        name = case['spec']['base_task_name']
        raw = torch.load(root/'init_files/libero_10'/f'{name}.pruned_init',map_location='cpu',weights_only=False)[key[1]]
        assert array_hash(np.asarray(raw,dtype=np.float64))==read(prior/'raw_initial_state_guard.json')['canonical_float64_sha256']
        env = ControlEnv(str(root/'bddl_files/libero_10'/f'{name}.bddl'),has_renderer=False,
                         has_offscreen_renderer=False,use_camera_obs=False)
        seed = case['spec']['policy_seed']
        np.random.seed(seed)
        torch.manual_seed(seed)
        try:
            env.seed(seed)
            env.reset()
            env.set_init_state(raw)
            for _ in range(10):
                obs,_,_,_ = env.step([0,0,0,0,0,0,-1])
            np.testing.assert_allclose(env.sim.get_state().flatten(),np.load(prior/'initial_sim_state.npy'),
                                       rtol=0,atol=1e-10)
            hand = np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),
                         obs['robot0_gripper_qpos']].astype(np.float32)
            assert array_hash(hand)==read(prior/'first_input.json')['proprio_sha256']
            landmarks = [env.env.object_states_dict[obj].get_geom_state()['pos'].copy() for obj in names]
        finally:
            env.close()
        rel = (np.asarray(landmarks)-hand[:3]).copy()
        current = Rotation.from_rotvec(hand[3:6])
        errors = {}
        for e, donor in demos.items():
            offset = (donor['points']-donor['pose'][0,:3])-rel
            translation = np.mean(np.sum(offset**2,axis=1))
            rot = (current*Rotation.from_rotvec(donor['pose'][0,3:6]).inv()).magnitude()
            errors[e] = dict(layout_rms_cm=float(100*np.sqrt(translation)),chooser_cost=float(translation+(.1*rot)**2))
        result[key] = errors,case['start_files']['initial_sim_state.npy']
        print(key,names,flush=True)
    return result


def main(out):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0,str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    lock = read(LOCK)
    ranked = starts(lock['cases'])
    ref = {r['case']:r for r in read(HERE/'mean_control_results/verified.json')['rows']}
    assert len(ranked)==20 and len(ref)==140
    rows = []
    for case in lock['cases']:
        cid = case['case_id']
        key = case['task_index'],case['spec']['init_state_id']
        choices, physical = ranked[key]
        assert physical==case['start_files']['initial_sim_state.npy']
        matched = ref[cid]
        best = min(choices.values(),key=lambda q:q['chooser_cost'])
        rows.append(dict(case=cid, task=key[0], category=case['category'],
                         visual_error=choices[matched['visual_donor']],mean_error=choices[matched['mean_donor']],
                         same_donor=matched['visual_donor']==matched['mean_donor'], oracle=best,
                         visual_success=matched['retrieval'],mean_success=matched['mean']))
    write(out/'verified.json',dict(rows=rows,physical_initializations=len(ranked),lock=sha(LOCK),
                                   scores=sha(HERE/'mean_control_results/verified.json'),
                                   new_policy_rollouts=0,plus_training_inputs=0))


if __name__=='__main__':
    main(Path(sys.argv[1]).absolute())
