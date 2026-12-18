"""Recover contact-point supervision from independently registered original clean frames."""

from collections import defaultdict
import os
from pathlib import Path
import sys

import numpy as np

from v33.common import ROOT,digest,now,sha,write
from v166_clean_object_motion_readout.probe import read,slurm_done
from v201_clean_foreground_support import masks


BASE=Path(__file__).resolve().parent
PLAN=BASE/'plan.json'
AXES=ROOT/'alignment/v142_projected_grasp/dataset_pixel_axes.json'
CAMERAS={'image':'agentview','wrist_image':'robot0_eye_in_hand'}
MIN_DELAY,MAX_DELAY=2,16
TRANSPORT_THRESHOLD=.02
XYZ_REPLAY_TOLERANCE=1e-5


def windows(state,length):
    for t in range(3,length-2):
        if state[t] and not state[t-3:t].any() and state[t:t+3].sum()>=2:
            yield t


def project_world(point,center,rotation,fovy,signs):
    xyz=rotation.T@(point-center)
    depth=-xyz[2]
    if depth<=0:
        return None
    axes=xyz[:2]/(depth*np.tan(np.deg2rad(fovy)/2))
    if np.max(np.abs(axes))>=1:
        return None
    return ((1+axes*signs)*.5).tolist()


def test():
    assert list(windows(np.array([0,0,0,1,1,0,0,0,1,0,1,0],bool),12))==[3,8]
    assert project_world(np.array([0.,0.,-.1]),np.zeros(3),np.eye(3),45,np.array([-1,-1]))==[.5,.5]
    assert project_world(np.array([0.,0.,.1]),np.zeros(3),np.eye(3),45,np.ones(2)) is None


def freeze():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not PLAN.exists()
    test()
    source=masks.BASE/'verified.json';verified=read(source)
    original=masks.checked()
    assert verified['plan']==original['identity_sha256'] and verified['original_clean_only']
    recover=masks.BASE/'endpoint_rescue_submission.json'
    slurm_done(read(recover)['audit'])
    axis=read(AXES)
    assert axis['signs']==[-1,-1]
    paths=[Path(__file__),BASE/'REPLAY_CPU.sbatch',BASE/'audit.py',BASE/'AUDIT_CPU.sbatch',
           source,masks.PLAN,recover,AXES,ROOT/'dataset_split_v3.json']
    coverage=defaultdict(lambda:defaultdict(set))
    files={}
    for ref,check in verified['sources'].items():
        assert sha(ref)==check
        p=read(ref)
        paths.append(Path(ref))
        labels=p['rows']
        assert p['policy_updates']==p['new_policy_rollouts']==p['synthetic_rgb_persisted']==0
        for row in labels:
            if row['camera']=='wrist_image':
                coverage[p['task']][row['split']].add(row['episode'])
        files[str(p['task'])]=ref
    assert set(files)==set(map(str,range(10)))
    p=dict(utc=now(),original_clean_only=True,mask_plan=original['identity_sha256'],labels=files,
           expected_episodes={str(t):{s:len(episodes) for s,episodes in group.items()} for t,group in coverage.items()},
           event='first bilateral contact after three contact-free samples, present at least twice in 3, and later moves same object >=2cm',
           min_delay=MIN_DELAY,max_delay=MAX_DELAY,wrist_axis_signs=axis['signs'],
           new_rgb_inputs=0,new_policy_updates=0,sources={str(f):sha(f) for f in paths})
    p['identity_sha256']=digest(p)
    write(PLAN,p)
    print(p['expected_episodes'],flush=True)


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['original_clean_only'] and p['new_rgb_inputs']==p['new_policy_updates']==0
    assert all(sha(f)==h for f,h in p['sources'].items())
    return p


def side_points(env,trace):
    data=env.sim.data
    index_by_geom={geom:index for index,group in enumerate(trace.targets) for geom in group}
    points=[[[],[]] for _ in trace.names]
    sides={geom:i for i,group in enumerate(trace.finger_geoms) for geom in group}
    for i in range(data.ncon):
        c=data.contact[i]
        for target,finger in ((c.geom1,c.geom2),(c.geom2,c.geom1)):
            if target in index_by_geom and finger in sides:
                points[index_by_geom[target]][sides[finger]].append(np.asarray(c.pos).copy())
    return np.asarray([[np.mean(v,axis=0) if v else np.full(3,np.nan) for v in g] for g in points])


def original_run(env,case,settings,limits):
    import pyarrow.parquet as pq
    from scipy.spatial.transform import Rotation
    from robosuite.utils.transform_utils import quat2axisangle
    from v149_background_contact_replay.replay import Trace

    parquet,params=(ROOT/case[k] for k in ('original_parquet','source_input'))
    assert sha(parquet)==case['parquet_sha256'] and sha(params)==case['source_input_sha256']
    d=pq.read_table(parquet,columns=['observation.state','action']).to_pandas()
    truth,act=(np.stack(d[k]) for k in ('observation.state','action'))
    with np.load(params,allow_pickle=False) as source:
        initial,commands=source['clean_raw_initial_state'],source['expert_actions']
    assert len(truth)==len(commands)==case['clean_steps']
    np.testing.assert_allclose(commands[:,:6],act[:,:6],rtol=0,atol=1e-6)
    np.testing.assert_allclose((1-commands[:,6])/2,act[:,6],rtol=0,atol=1e-6)
    env.reset();env.set_init_state(initial)
    for _ in range(settings['warmup_steps']):
        obs,_,_,_=env.step([0,0,0,0,0,0,-1])
    labels=Trace(env)
    sim=env.sim
    idx=sim.model.camera_name2id(CAMERAS['wrist_image'])
    camera_fov=float(sim.model.cam_fovy[idx])
    xyz=[];rot=[];near=[];cameras=[];pose=[]
    for i,command in enumerate(commands):
        actual=np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]
        target=truth[i]
        delta=float(np.linalg.norm(actual[:3]-target[:3]))
        turn=float((Rotation.from_rotvec(actual[3:6]).inv()*Rotation.from_rotvec(target[3:6])).magnitude())
        aperture=float(np.abs(actual[6:]-target[6:]).max())
        pose.append(delta<=limits['max_position_metres'] and turn<=limits['max_rotation_radians']
                    and aperture<=limits['max_gripper_metres'])
        xyz.append(sim.data.body_xpos[labels.bodies].copy())
        rot.append(sim.data.body_xmat[labels.bodies].reshape(-1,3,3).copy())
        near.append(side_points(env,labels))
        cameras.append((sim.data.cam_xpos[idx].copy(),sim.data.cam_xmat[idx].reshape(3,3).copy()))
        obs,_,done,_=env.step(command.tolist())
    return dict(names=labels.names,movable=labels.movable,positions=np.asarray(xyz),rotation=np.asarray(rot),near=np.asarray(near),
                pose=np.asarray(pose,dtype=bool),cameras=cameras,fov=camera_fov,completed=bool(done and env.check_success()))


def labels_for(sample,selected,admitted):
    from v209_temporal_foreground_correspondence.data import pack

    case=selected['replay']
    archived=Path(selected['registration'])
    assert sha(archived)==selected['registration_sha256']
    anchors={r['frame']:r for r in read(archived)['rows']}
    positions,point,rotation=(sample[k] for k in ('positions','near','rotation'))
    length=len(positions);found=[]
    mismatch=dict(endpoint=int(not sample['completed']),bilateral=0,transport=0,registered=0,inside_mask=0)
    if not sample['completed']:
        return found,mismatch
    for j,name in enumerate(sample['names']):
        if not sample['movable'][j]:
            continue
        bond=np.isfinite(point[:,j]).all(axis=(1,2))
        in_view=admitted.get(name,{})
        for event in windows(bond,length):
            mismatch['bilateral']+=1
            travel=float(np.linalg.norm(positions[event:min(event+24,length),j]-positions[event,j],axis=1).max())
            if travel<TRANSPORT_THRESHOLD:
                continue
            mismatch['transport']+=1
            prev=(event//8)*8;next_frame=prev+8
            if not all(frame in anchors and anchors[frame]['pose_ok'] and
                       np.linalg.norm(positions[frame,j]-anchors[frame]['replay_object_xyz'][name])<=XYZ_REPLAY_TOLERANCE
                       for frame in (prev,next_frame)):
                continue
            local=(point[event,j]-positions[event,j])@rotation[event,j]
            mismatch['registered']+=1
            for t in sorted((t for t in in_view if MIN_DELAY<=event-t<=MAX_DELAY),reverse=True)[:2]:
                if not sample['pose'][t:event+3].all() or np.isfinite(point[t,j]).any():
                    continue
                if np.linalg.norm(positions[t,j]-anchors[t]['replay_object_xyz'][name])>XYZ_REPLAY_TOLERANCE:
                    continue
                where=local@rotation[t,j].T+positions[t,j]
                cx,cr=sample['cameras'][t]
                pixels=[project_world(k,cx,cr,sample['fov'],np.array([-1,-1])) for k in where]
                if any(v is None for v in pixels):
                    continue
                grid=in_view[t]
                seen=np.argwhere(grid.reshape(14,14)>0)
                coordinates=np.asarray([np.floor(np.asarray(uv)[::-1]*14).astype(int) for uv in pixels])
                if max(np.abs(seen[None]-coordinates[:,None]).max(-1).min(-1))>1:
                    continue
                mismatch['inside_mask']+=1
                found.append(dict(episode=case['episode'],split=case['split'],frame=t,event=event,object=name,
                                  left=pixels[0],right=pixels[1],mask=pack(grid),points_object=local.tolist(),
                                  pose_all_verified=True,verified_bracketing_frame_ids=[prev,next_frame],
                                  transport_metres=travel,bilateral_before_after=bond[event-3:event+3].tolist()))
    return found,mismatch


def run(task):
    from simulator_logging import prepare_simulator_logging

    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    p=checked()
    original=masks.checked()
    spec=original['tasks'][task]
    assert p['mask_plan']==original['identity_sha256']
    out=BASE/f"CPU_{os.environ['SLURM_JOB_ID']}_t{task:02d}";out.mkdir()
    vendor=ROOT/'phase1/vendor/LIBERO'
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(vendor))
    prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv

    resource=read(p['labels'][str(task)])
    assert resource['plan']==original['identity_sha256'] and sha(resource['coverage'])==resource['coverage_sha256']
    with np.load(resource['coverage'],allow_pickle=False) as archive:
        grids=archive['coverage']
    admitted=defaultdict(lambda:defaultdict(dict))
    for row,g in zip(resource['rows'],grids,strict=True):
        if row['camera']=='wrist_image':
            admitted[row['episode']][row['object']][row['frame']]=g
    options=dict(has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    bddl=vendor/'libero/libero/bddl_files/libero_10'/f"{spec['bddl']}.bddl"
    env=ControlEnv(str(bddl),**options)
    env.seed(spec['settings']['seed'])
    rows=[];counts=[]
    try:
        for member in spec['cases']:
            case=member['replay']
            ep=case['episode']
            if ep not in admitted:
                continue
            sample=original_run(env,case,spec['settings'],spec['admission'])
            hits,summary=labels_for(sample,member,admitted[ep])
            rows.extend(hits)
            counts.append(dict(episode=ep,split=case['split'],**summary))
            if len(counts)%5==0:
                print('CLEAN_PHYSICAL_READBACK',task,len(counts),len(rows),flush=True)
    finally:
        env.close()
    write(out/'completed.json',dict(utc=now(),job=os.environ['SLURM_JOB_ID'],node=os.environ['SLURMD_NODENAME'],
                 task=task,plan=p['identity_sha256'],rows=rows,episodes=counts,original_clean_only=True,new_rgb_inputs=0,
                 policy_updates=0,new_policy_rollouts=0))


if __name__=='__main__':
    freeze() if sys.argv[1]=='--freeze' else run(int(sys.argv[1]))
