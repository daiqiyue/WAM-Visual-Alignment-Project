"""Verify original per-frame states when a clean moka demonstration replay drifts."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from v33.common import ROOT, allocation, digest, now, sha, write
from v150_clean_demo_physics.range_h5 import RangeFile
from v164_clean_object_registration import probe as registration


BASE = Path(__file__).resolve().parent
SOURCE = ROOT/'alignment/v165_clean_transport_registration/plan.json'
PLAN = BASE/'plan.json'


def read(path):
    return json.loads(Path(path).read_bytes())


def prepare():
    import h5py

    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    previous=read(SOURCE); item=previous['tasks']['moka']
    assert previous['only_original_clean'] and item['by_split']=={'train':33,'validation':8} and not item['unmatched']
    job=os.environ['SLURM_JOB_ID']; out=BASE/f'CPU_{job}';out.mkdir()
    rows=[]
    with RangeFile(item['official_source'],byte_limit=160*1024**2) as remote,h5py.File(remote,'r') as h5:
        raw=h5['data']
        for record in item['records']:
            source=ROOT/record['source_input']; assert sha(source)==record['source_input_sha256']
            with np.load(source,allow_pickle=False) as parsed:
                indices=parsed['raw_frames']; assert len(indices)==record['clean_steps']
                frames=np.arange(0,len(indices),registration.STRIDE)
                raw_frames=indices[frames]
            states=raw[record['raw_demo']]['states'][raw_frames]
            assert states.ndim==2 and len(states)==len(frames) and np.isfinite(states).all()
            filename=out/f"episode_{record['episode']}.npz"
            np.savez_compressed(filename,frames=frames,raw_frames=raw_frames,exact_stored_states=states)
            rows.append(dict(record,states=str(filename),states_sha256=sha(filename)))
        downloaded=remote.downloaded
    payload=dict(job=job,utc=now(),original_moka_scope='all recorded and matched original episodes',only_original_clean=True,
                 records=rows,bddl=item['bddl'],admission=previous['admission'],range_bytes=downloaded,
                 sources={str(path):sha(path) for path in (Path(__file__),SOURCE,Path(registration.__file__))})
    payload['identity_sha256']=digest(payload)
    write(PLAN,payload)
    print(len(rows),downloaded,flush=True)


def check_episode(env,record,admission):
    from mujoco import mjtObj
    from robosuite.utils.transform_utils import quat2axisangle
    from v149_background_contact_replay.replay import Trace

    f=Path(record['states']);assert sha(f)==record['states_sha256']
    with np.load(f,allow_pickle=False) as file:
        frames,source,states=(file[k] for k in ('frames','raw_frames','exact_stored_states'))
    assert np.array_equal(frames,np.arange(0,record['clean_steps'],registration.STRIDE)) and (np.diff(source)>0).all()
    archive=ROOT/record['original_parquet'];assert sha(archive)==record['parquet_sha256']
    truth=np.stack(pq.read_table(archive,columns=['observation.state']).to_pandas()['observation.state'])
    views={k:registration.sampled_frames(ROOT,v,set(frames),len(truth)) for k,v in record['existing_videos'].items()}
    env.reset(); trace=Trace(env); masks=registration.segmentation_geoms(env,trace)
    rows=[]
    for frame,raw,state in zip(frames,source,states,strict=True):
        obs=env.regenerate_obs_from_state(state)
        q=np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]
        true=truth[frame]
        xyz=float(np.linalg.norm(q[:3]-true[:3])); rot=float((Rotation.from_rotvec(q[3:6]).inv()*Rotation.from_rotvec(true[3:6])).magnitude())
        aperture=float(np.abs(q[6:]-true[6:]).max())
        good=xyz<=admission['max_position_metres'] and rot<=admission['max_rotation_radians'] and aperture<=admission['max_gripper_metres']
        scores={name:{} for name in masks}
        for view,camera in registration.CAMERAS.items():
            if good:
                seg=env.sim.render(width=256,height=256,camera_name=camera,segmentation=True)[::-1,::-1]
                original=registration.gray(views[view][frame]);rendered=registration.gray(obs[camera+'_image'][::-1,::-1])
                for name, geoms in masks.items():
                    pixels=(seg[:,:,0]==int(mjtObj.mjOBJ_GEOM))&np.isin(seg[:,:,1],geoms)
                    scores[name][view]=registration.corroborate(rendered,original,pixels)
            else:
                for name in masks:scores[name][view]=dict(accepted=False,reason='original_proprio_mismatch')
        coords={name:env.sim.data.body_xpos[env.env.obj_body_id[name]].tolist() for name in masks}
        rows.append(dict(frame=int(frame),raw_frame=int(raw),pose_ok=good,position_error_m=xyz,orientation_error_rad=rot,
                         aperture_error_m=aperture,views=scores,replay_object_xyz=coords))
    result=dict(episode=record['episode'],split=record['split'],rows=rows); result['metrics']=registration.metric(result)
    return result


def run():
    import torch
    from bind_egl_cuda import bind_egl_to_current_cuda
    from simulator_logging import prepare_simulator_logging

    info=allocation(); assert 'H100' in torch.cuda.get_device_name().upper()
    p=read(PLAN);assert p['only_original_clean'] and p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in p['sources'].items())
    job=os.environ['SLURM_JOB_ID']; out=BASE/f'GPU_{job}';out.mkdir()
    vendor=ROOT/'phase1/vendor/LIBERO';sys.path.insert(0,str(vendor))
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    prepare_simulator_logging(out);bind_egl_to_current_cuda(out/'binding')
    from libero.libero.envs import OffScreenRenderEnv

    registration.cv2.setNumThreads(1)
    env=OffScreenRenderEnv(bddl_file_name=str(vendor/'libero/libero/bddl_files/libero_10'/f"{p['bddl']}.bddl"),camera_heights=256,camera_widths=256)
    env.seed(0)
    results=[]
    try:
        for record in p['records']:
            result=check_episode(env,record,p['admission'])
            path=out/f"episode_{record['episode']}.json";write(path,result)
            results.append(dict(episode=record['episode'],split=record['split'],metrics=result['metrics'],sha256=sha(path)))
            write(out/'progress.json',results)
    finally:
        env.close()
    write(out/'completed.json',dict(job=job,utc=now(),plan=p['identity_sha256'],results=results,
                                    original_clean_only=True,training_updates=0,scored_rollouts=0))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('--prepare',action='store_true')
    prepare() if cli.parse_args().prepare else run()
