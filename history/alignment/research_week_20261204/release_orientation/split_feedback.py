"""Reproduce the cup intervention and separate its two position inputs."""

import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from v33.common import ROOT, sha, write
from v33.evaluate import array_hash
from v291_refresh_failure_physics.replay import VENDOR
from simulator_logging import prepare_simulator_logging
from research_week_20261204.grasp_handoff.model import read
from research_week_20261204.placement_settle.bank import position
from research_week_20261204.pre_release_geometry.control import load_events
from research_week_20261204.scene_registered_demo.run import choose, displacement
from research_week_20261204.scene_visual.validate import Trace, load
from .measure import HERE, W, make_pose
from . import split_control

ARMS = ('estimates', 'receiver_truth', 'subject_truth', 'both_truth')


def feedback(arm, receiver, donor_offset):
    use_receiver = arm in ('receiver_truth', 'both_truth')
    use_subject = arm in ('subject_truth', 'both_truth')

    def correction(env, event, desired, hand):
        target = position(env, event['target']) if use_receiver else receiver
        obj = position(env, event['subject']) if use_subject else (
            hand[:3]+Rotation.from_rotvec(hand[3:6]).apply(donor_offset))
        return target+desired-obj

    return correction


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    out = HERE / f'split_feedback_{os.environ["SLURM_JOB_ID"]}'
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0, str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv

    plan = W/'grasp_aware_retrieval/direct_plan_7573692/plan.json'
    mug = HERE/'mug_followup_7576037/verified.json'
    oracle = HERE/'mug_translation_7576160/verified.json'
    measured = {r['case']:r for r in read(mug)['rows']}
    original = {(r['case'],r['arm']):r for r in read(oracle)['rows']}
    cases = [r for r in read(plan)['cases'] if r['case']['case_id'] in measured]
    assert len(cases) == 4 and all(r['bank_task'] == 0 for r in cases)
    bank = W/'placement_settle/bank_7574216'
    targets = bank/'medians.json'
    assert sha(targets) == read(bank/'verified.json')['medians']
    offsets = W/'grasp_offset_transfer/bank_7560799/task_0/records.json'
    assert sha(offsets) == read(offsets.parents[1]/'verified.json')['assets'][str(offsets)]
    offset_records = read(offsets)['records']
    center = read(targets)['0']
    _, library = load(0)
    all_events = load_events(0)
    vendor = VENDOR/'libero/libero'
    samples, commands = [], {}
    manifest = {str(p):sha(p) for p in (plan,mug,oracle,targets,offsets,Path(__file__),
                                        Path(split_control.__file__),HERE/'split_protocol.md')}
    for item in cases:
        case = item['case']
        cid = case['case_id']
        saved = Path(item['base'])
        r = read(saved)
        for fn, field in [('initial_sim_state.npy','initial'),('metadata.json','metadata'),('actions.npy','actions')]:
            assert sha(saved.parent/fn) == r[field]
            manifest[str(saved.parent/fn)] = r[field]
        archived = np.load(saved.parent/'actions.npy')
        expected = np.load(saved.parent/'initial_sim_state.npy')
        name = case['spec']['base_task_name']
        init = vendor/'init_files/libero_10'/f'{name}.pruned_init'
        initial = torch.load(init,map_location='cpu',weights_only=False)[case['spec']['init_state_id']]
        assert array_hash(np.asarray(initial,dtype=np.float64)) == read(saved.parent/'raw_initial_state_guard.json')['canonical_float64_sha256']
        assert sha(case['canonical_start_reference']) == case['canonical_reference_sha256']
        guard = read(case['canonical_start_reference'])
        points = np.asarray(r['scene_xyz'])

        def pose(obs):
            return make_pose(obs).astype(np.float32)

        for arm in ARMS:
            env = ControlEnv(str(vendor/'bddl_files/libero_10'/f'{name}.bddl'),has_renderer=False,
                             has_offscreen_renderer=False,use_camera_obs=False)
            try:
                seed = case['spec']['policy_seed']
                np.random.seed(seed)
                torch.manual_seed(seed)
                env.seed(seed)
                env.reset()
                env.set_init_state(initial)
                for _ in range(10):
                    obs,_,_,_ = env.step([0,0,0,0,0,0,-1])
                np.testing.assert_allclose(env.get_sim_state(),expected,atol=1e-10,rtol=0)
                start = pose(obs)
                assert array_hash(start) == guard['proprio_sha256']
                donor = choose(library,start.astype(float),points)
                assert donor['e'] == r['source'] == measured[cid]['donor']
                x = donor['pose'][:,:3]
                shift = displacement(x,np.vstack([x[0],donor['points']]),np.vstack([start.astype(float)[:3],points]))
                event, = [e for e in all_events[str(donor['e'])] if e['subject']=='porcelain_mug_1']
                k = event['release']-1
                assert k == measured[cid]['release']
                donor_offset, = [x['local'] for x in offset_records[str(donor['e'])]
                                 if x['end'] == k and x['subject'] == event['subject']]
                estimate = feedback(arm,points[int(event['role'])],donor_offset)
                a, success, release, goals = split_control.rollout(env,obs,pose,donor,shift,[event],center,Trace,estimate)
            finally:
                env.close()
            np.testing.assert_array_equal(a[:k],archived[:k])
            assert len(release)==1 and release[k]['opened']
            if arm == 'both_truth':
                prev = original[cid,'oracle3d']
                assert array_hash(a) == prev['action_sha'] and len(a) == prev['steps']
                assert success == prev['success'] and goals == prev['goals']
            commands[f'{cid}/{arm}'] = a
            samples.append(dict(case=cid,arm=arm,success=bool(success),steps=len(a),goals=goals,
                                release=release[k],action_sha=array_hash(a),prefix_sha=array_hash(a[:k])))
            write(out/'completed_prefix.json',samples)
            print(cid,arm,success,goals,flush=True)
    counts = {a:sum(r['success'] for r in samples if r['arm']==a) for a in ARMS}
    assert len(samples) == 16 and counts['both_truth'] == 4
    chosen = [a for a in ('receiver_truth','subject_truth') if counts[a]>=3 and counts[a]-counts['estimates']>=2]
    choice = max(chosen,key=counts.get) if chosen else None
    traj = out/'actions.npz'
    np.savez_compressed(traj,**commands)
    write(out/'verified.json',dict(rows=samples,counts=counts,qualifying_component=choice,new_policy_rollouts=0,
                                   scored_new_plus=0,actions=sha(traj),sources=manifest))


if __name__ == '__main__':
    run()
