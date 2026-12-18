"""Recover camera calibration for archived predictions, reproducing logged camera hashes."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ALIGN = ROOT/'alignment'
VIEWS = ('agentview', 'robot0_eye_in_hand')


def read(p):
    return json.loads(Path(p).read_bytes())


def arr_hash(x):
    return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()


def run(suite, out):
    assert suite in ('clean', 'plus') and os.environ['MUJOCO_GL']=='disable'
    vendor = ROOT/('phase1/vendor/LIBERO' if suite=='clean' else 'alignment/vendor/LIBERO-plus')
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/('phase1/configs/libero' if suite=='clean' else 'alignment/configs/libero_plus'))
    sys.path.insert(0, str(vendor))
    from simulator_logging import prepare_simulator_logging
    prepare_simulator_logging(out)
    import torch
    from libero.libero.envs import env_wrapper
    assert Path(env_wrapper.__file__).resolve().is_relative_to(vendor.resolve())
    runs = read(ALIGN/'v250_background_pregrasp_replay/plan.json')['episodes']
    archive = ALIGN/'v321_grasp_background_transfer'
    preds = read(archive/('GPU_7231774' if suite=='clean' else 'GPU_7231775')/'completed.json')['rows']
    protocol = {r['case_id']:r['spec'] for r in read(ALIGN/'v110_key_selected_evaluation/evaluation_protocol.json')['cases']}
    cameras = {}
    for case,row in preds.items():
        rec, spec = runs[row['clean']], protocol[case]
        seed = spec['policy_seed']
        assert seed==rec['seed'] and spec['init_state_id']==rec['init_id']
        np.random.seed(seed)
        torch.manual_seed(seed)
        base = vendor/'libero/libero'
        bddl = base/'bddl_files/libero_10'/(spec.get('name',spec['base_task_name'])+'.bddl')
        env = env_wrapper.ControlEnv(str(bddl), has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
        try:
            env.seed(seed)
            env.reset()
            initial = torch.load(base/'init_files/libero_10'/(spec['base_task_name']+'.pruned_init'),map_location='cpu',weights_only=False)[rec['init_id']]
            assert arr_hash(np.asarray(initial,dtype=np.float64))==rec['raw_hash']
            env.set_init_state(initial)
            for _ in range(10):
                env.step([0,0,0,0,0,0,-1])
            for action in np.load(rec['actions'],allow_pickle=False)[:row['stamp']['frame']]:
                _,_,done,_=env.step(action.tolist())
                assert not done
            assert arr_hash(env.sim.get_state().flatten())==row['stamp']['exact_physics_hash']
            cams = []
            for name in VIEWS:
                i = env.sim.model.camera_name2id(name)
                cam = np.r_[env.sim.data.cam_xpos[i],env.sim.data.cam_xmat[i],env.sim.model.cam_fovy[i]]
                assert arr_hash(cam)==row['views'][name]['camera'], (case,name)
                cams.append(cam.tolist())
            assert arr_hash(cams)==row['stamp']['cameras']
            cameras[case] = cams
        finally:
            env.close()
        print(case,flush=True)
    (out/(suite+'_cameras.json')).write_text(json.dumps(cameras))


if __name__=='__main__':
    run(sys.argv[1], Path(sys.argv[2]))
