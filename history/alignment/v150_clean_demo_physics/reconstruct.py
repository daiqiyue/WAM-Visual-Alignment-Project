"""Reconstruct a few clean episodes and verify replayed state against the existing clean recordings."""

import json
import os
from pathlib import Path
import sys

import av
import numpy as np
import pyarrow.parquet as pq
import torch

from v33.common import ROOT, allocation, digest, now, sha, write
from v149_background_contact_replay.replay import Trace

from .link_drawer import FILENAME, metrics
from .prepare_reconstruction import BASE, LOCK


def sampled_frames(root, info, indices, expected):
    path=root/info['path']
    assert sha(path)==info['sha256']
    found = {}
    with av.open(str(path)) as source:
        n = 0
        for i, frame in enumerate(source.decode(video=0)):
            if i in indices:
                found[i] = frame.to_ndarray(format='rgb24')
            n += 1
    assert n==expected and set(found)==indices
    return found


def reconstruct(env, case, p, folder):
    from robosuite.utils.transform_utils import quat2axisangle

    parquet,input_file=(ROOT/case[name] for name in ('original_parquet','source_input'))
    assert sha(parquet)==case['parquet_sha256'] and sha(input_file)==case['source_input_sha256']
    item = pq.read_table(parquet,columns=['observation.state','action']).to_pandas()
    truth, logged = (np.stack(item[k]) for k in ('observation.state','action'))
    with np.load(input_file,allow_pickle=False) as inputs:
        init, commands = (inputs[k] for k in ('clean_raw_initial_state','expert_actions'))
    sim_actions=commands.copy()
    sim_actions[:,6]=(1-sim_actions[:,6])/2
    assert np.max(np.abs(sim_actions-logged))<1e-6
    sample = set(np.rint(np.linspace(0,len(commands)-1,5)).astype(int))
    source_views={k:sampled_frames(ROOT,v,sample,len(commands)) for k,v in case['existing_videos'].items()}
    env.reset()
    env.set_init_state(init)
    for _ in range(p['settings']['warmup_steps']):
        obs,_,_,_=env.step([0,0,0,0,0,0,-1])
    trace=Trace(env)
    poses=[]
    pixels={k:{} for k in source_views}
    for i, command in enumerate(commands):
        trace.record(env,None if i==0 else bool(commands[i-1,6]>0))
        poses.append(np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']])
        if i in sample:
            for view, name in [('image','agentview_image'),('wrist_image','robot0_eye_in_hand_image')]:
                archived=source_views[view][i].astype(np.float32)
                simulated=obs[name].astype(np.float32)
                pixels[view][str(i)]=dict(rotated_180_mae=float(np.abs(simulated[::-1,::-1]-archived).mean()),
                                          unchanged_mae=float(np.abs(simulated-archived).mean()))
        obs,_,done,_=env.step(command.tolist())
    trace.record(env,bool(commands[-1,6]>0))
    errors=metrics(np.array(poses),truth)
    limits=p['admission']
    passed=bool(done and env.check_success() and errors['position_metres']['max']<=limits['max_position_metres']
              and errors['orientation_radians']['max']<=limits['max_rotation_radians']
              and errors['gripper_metres']['max']<=limits['max_gripper_metres']
              and max(v['rotated_180_mae'] for view in pixels.values() for v in view.values())<=limits['maximum_each_camera_sample_pixel_mae'])
    if passed:
        trace.save(folder/f"candidate_clean_telemetry_{case['episode']}.json")
    return dict(episode=case['episode'],split=case['split'],steps=len(poses),matched_known_clean_rgb_and_state=passed,
                position_orientation_aperture_errors=errors,sampled_both_camera_mae=pixels,
                simulator_done=bool(done),simulator_success=bool(env.check_success()))


def run():
    info=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    p=json.loads(LOCK.read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(ROOT/f)==v for f,v in p['source_sha256'].items())
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    vendor=ROOT/'phase1/vendor/LIBERO'
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(vendor))
    from bind_egl_cuda import bind_egl_to_current_cuda
    from simulator_logging import prepare_simulator_logging

    prepare_simulator_logging(out)
    bind_egl_to_current_cuda(out/'binding')
    from libero.libero.envs import OffScreenRenderEnv

    name=FILENAME.replace('_demo.hdf5','.bddl')
    env=OffScreenRenderEnv(bddl_file_name=str(vendor/'libero/libero/bddl_files/libero_10'/name),camera_heights=256,camera_widths=256)
    env.seed(p['settings']['seed'])
    results=[]
    try:
        for case in p['records']:
            evidence=reconstruct(env,case,p,out)
            results.append(evidence)
            print('RECONSTRUCT_CLEAN',evidence['episode'],evidence['matched_known_clean_rgb_and_state'],
                  evidence['position_orientation_aperture_errors']['position_metres'],flush=True)
            write(out/'progress.json',results)
    finally:
        env.close()
    write(out/'completed.json',dict(utc=now(),node=info['NodeList'],plan=p['identity_sha256'],results=results,
                                   new_policy_rollouts=0,training_updates=0,no_plus_data=True,
                                   accepted_examples=sum(r['matched_known_clean_rgb_and_state'] for r in results)))


if __name__ == '__main__':
    run()
