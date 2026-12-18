"""Decompose first live clean failures by replaying their exact command arrays."""

import os
from pathlib import Path
import sys

import numpy as np
import torch

from simulator_logging import prepare_simulator_logging
from v33.common import ROOT, sha, write
from v33.evaluate import array_hash
from research_week_20261204.grasp_handoff.model import read
from research_week_20261204.placement_settle.bank import position
from research_week_20261204.scene_visual.validate import Trace, labels
from .early_receiver_direct_plan import ARMS, HERE


def main(trial):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    out = HERE/f'early_live_replay_{os.environ["SLURM_JOB_ID"]}'
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv

    lock = HERE/'early_receiver_direct_lock.json'
    case, = [r for r in read(lock)['cases'] if r['case_id']==trial.name]
    assert case['suite']=='clean' and case['bank_task']==0
    source = labels.probe.mine.VENDOR/'libero/libero'
    task = case['spec']['base_task_name']
    init = source/'init_files/libero_10'/f'{task}.pruned_init'
    initial = torch.load(init,map_location='cpu',weights_only=False)[case['spec']['init_state_id']]
    start = np.asarray(initial,dtype=np.float64)
    results = []
    proof = {str(lock):sha(lock),str(Path(__file__)):sha(Path(__file__))}
    for arm in ARMS:
        p = trial/arm
        ref = read(p/'verified.json')
        assert ref['case']==trial.name and ref['lock']==sha(lock)
        for f,k in [('actions.npy','actions'),('metadata.json','metadata'),('initial_sim_state.npy','initial')]:
            assert sha(p/f)==ref[k]
            proof[str(p/f)] = ref[k]
        seed = case['spec']['policy_seed']
        assert array_hash(start)==read(p/'raw_initial_state_guard.json')['canonical_float64_sha256']
        actions = np.load(p/'actions.npy')
        env = ControlEnv(str(source/'bddl_files/libero_10'/f'{task}.bddl'),has_renderer=False,
                         has_offscreen_renderer=False,use_camera_obs=False)
        try:
            env.seed(seed)
            env.reset()
            env.set_init_state(initial)
            for _ in range(10):
                env.step([0,0,0,0,0,0,-1])
            np.testing.assert_allclose(env.get_sim_state(),np.load(p/'initial_sim_state.npy'),rtol=0,atol=1e-10)
            sensor = Trace(env)
            tracked = sensor.names.index(sensor.subject_bodies['porcelain_mug_1'])
            opening = ref['holds'][0]['physical']+16 if ref['holds'] else 146
            assert actions[opening,6]<0
            frames = {146,opening,opening+8,opening+16,len(actions)}
            samples = []
            for k in range(len(actions)+1):
                if k in frames:
                    goals = {'/'.join(g):bool(env.env._eval_predicate(g)) for g in sensor.goals}
                    sensor.samples.clear()
                    sensor.record(env,None)
                    plate = position(env,'plate_1')
                    mug = position(env,'porcelain_mug_1')
                    samples.append(dict(step=k,plate=plate.tolist(),mug=mug.tolist(),mug_relative_cm=(100*(mug-plate)).tolist(),
                                        held=bool(sensor.samples[-1][1][tracked]==3),goals=goals))
                if k<len(actions):
                    _,_,done,_ = env.step(actions[k].tolist())
                    if k<len(actions)-1:
                        assert not done and not env.check_success()
            assert bool(env.check_success())==bool(ref['success'])
        finally:
            env.close()
        results.append(dict(arm=arm,opening=opening,plate=ref['plate'],samples=samples,steps=len(actions),success=ref['success']))
        print(arm,opening,samples[-1]['goals'],flush=True)
    write(out/'verified.json',dict(case=trial.name,rows=results,proof=proof,new_policy_rollouts=0,plus_inputs=0))


if __name__=='__main__':
    main(Path(sys.argv[1]).absolute())
