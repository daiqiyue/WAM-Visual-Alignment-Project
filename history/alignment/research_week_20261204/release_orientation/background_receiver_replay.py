"""Explain the single paired background gain without fitting on these cases."""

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
from .early_receiver_direct_plan import HERE

CASES = ('plus_t04_c1_v0_i07','plus_t04_c1_v1_i07')
ARMS = ('matched_hold','scene_receiver','mesh_receiver')


def main(job):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    out = HERE/f'background_receiver_replay_{os.environ["SLURM_JOB_ID"]}'
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv

    registered = HERE/'early_receiver_direct_lock.json'
    lock = {c['case_id']:c for c in read(registered)['cases'] if c['case_id'] in CASES}
    completed = HERE/f'early_direct_{job}'/'completed.json'
    d = read(completed)
    assert d['category']=='Background Textures' and d['lock']==sha(registered)
    rows = {(r['case'],r['arm']):r for r in d['rows']}
    assert rows[CASES[0],'mesh_receiver']['initial']==rows[CASES[1],'mesh_receiver']['initial']
    assert rows[CASES[1],'mesh_receiver']['success']==1 and rows[CASES[0],'mesh_receiver']['success']==0
    assert all(rows[c,a]['success']==0 for c in CASES for a in ('matched_hold','scene_receiver'))
    vendor = labels.probe.mine.VENDOR/'libero/libero'
    proof = {str(p):sha(p) for p in (registered,completed,Path(__file__))}
    results = []
    for cid in CASES:
        spec = lock[cid]['spec']
        task = spec['base_task_name']
        init = vendor/'init_files/libero_10'/f'{task}.pruned_init'
        initial = torch.load(init,map_location='cpu',weights_only=False)[spec['init_state_id']]
        for arm in ARMS:
            ref = rows[cid,arm]
            path = Path(ref['data_dir'])
            assert not ref['reused_from_base']
            for f,k in [('actions.npy','actions'),('initial_sim_state.npy','initial'),('metadata.json','metadata')]:
                assert sha(path/f)==ref[k]
                proof[str(path/f)] = ref[k]
            assert array_hash(np.asarray(initial,dtype=np.float64))==read(path/'raw_initial_state_guard.json')['canonical_float64_sha256']
            actions = np.load(path/'actions.npy')
            hold, = ref['holds']
            opening = hold['physical']+16
            assert hold['source_opening_executed'] and actions[opening,6]<0
            env = ControlEnv(str(vendor/'bddl_files/libero_10'/f'{task}.bddl'),has_renderer=False,
                             has_offscreen_renderer=False,use_camera_obs=False)
            try:
                env.seed(spec['policy_seed'])
                env.reset()
                env.set_init_state(initial)
                for _ in range(10):
                    env.step([0,0,0,0,0,0,-1])
                np.testing.assert_allclose(env.get_sim_state(),np.load(path/'initial_sim_state.npy'),rtol=0,atol=1e-10)
                expected = {0,hold['physical'],opening,opening+16,len(actions)}
                tracer = Trace(env)
                pad = tracer.names.index(tracer.subject_bodies['porcelain_mug_1'])
                samples = []
                for k in range(len(actions)+1):
                    if k in expected:
                        tracer.samples.clear()
                        tracer.record(env,None)
                        plate = position(env,'plate_1')
                        mug = position(env,'porcelain_mug_1')
                        goals = {'/'.join(p):bool(env.env._eval_predicate(p)) for p in tracer.goals}
                        samples.append(dict(step=k,plate=plate.tolist(),mug_relative_cm=(100*(mug-plate)).tolist(),
                                            held=bool(tracer.samples[-1][1][pad]==3),goals=goals))
                    if k<len(actions):
                        _,_,done,_ = env.step(actions[k].tolist())
                        if k<len(actions)-1:
                            assert not done and not env.check_success()
                assert int(env.check_success())==ref['success']
            finally:
                env.close()
            err = float(100*np.linalg.norm(np.asarray(ref['plate'])-samples[0]['plate'])) if ref['plate'] is not None else None
            results.append(dict(case=cid,arm=arm,source=ref['source'],opening=opening,initial_receiver_error_cm=err,
                                success=ref['success'],steps=len(actions),samples=samples))
            print(cid,arm,ref['success'],err,samples[-1]['goals'],flush=True)
    assert len(results)==len(CASES)*len(ARMS)
    write(out/'verified.json',dict(rows=results,proof=proof,physical_replay_count=len(results),new_policy_rollouts=0,
                                  plus_training_inputs=0,scope='exact action replay with original clean physics after matched initial state'))


if __name__=='__main__':
    main(int(sys.argv[1]))
