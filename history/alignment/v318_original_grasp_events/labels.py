"""Recover stable-grasp lead-in supervision from synchronized original clean state and RGB indices."""
from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from v33.common import ROOT, digest, now, sha, write
from v149_background_contact_replay.replay import Trace,touching
from v150_clean_demo_physics.range_h5 import RangeFile
from v227_clean_metric_geometry.depth import read
from v309_clean_fixture_label_pool.labels import slurm
from v308_clean_xml_fixture_registration import probe

BASE=Path(__file__).resolve().parent
PLAN=BASE/"plan.json"
HOLDS=3
MOVE=.02
HORIZON=24
LEADS=(8,16,32)
VIEWS=("agentview","robot0_eye_in_hand")
SPLIT=ROOT/"dataset_split_v3.json"


def freeze():
    assert not PLAN.exists()
    episodes={e["episode_index"]:e for e in read(SPLIT)["episodes"]}
    source_dir=ROOT/"alignment/v169_clean_object_coverage"
    paths=[source_dir/f"plan_t{t:02d}.json" for t in (0,1,2,4,5,6,8,9)]
    paths.append(ROOT/"alignment/v165_clean_transport_registration/plan.json")
    all_tasks={}
    files=[*paths,Path(__file__),BASE/"CPU.sbatch",BASE/"AUDIT_CPU.sbatch",SPLIT,
           Path(probe.__file__),source_dir/"matches_verified.json"]
    for path in paths:
        p=read(path)
        assert p["only_original_clean"] and p["no_policy_updates"]
        for entry in p["tasks"].values():
            cases=entry["records"]
            assert not entry["unmatched"] and len({r["raw_demo"] for r in cases})==len(cases)
            t,={episodes[r["episode"]]["task_index"] for r in cases}
            bddl=probe.mine.VENDOR/"libero/libero/bddl_files/libero_10"/f"{entry['bddl']}.bddl"
            assert all(episodes[r["episode"]]["split"]==r["split"] for r in cases)
            key=str(t)
            assert key not in all_tasks
            files.append(bddl)
            all_tasks[key]=dict(bddl=str(bddl),url=entry["official_source"],limits=p["admission"],records=cases)
    seen=[r["episode"] for entry in all_tasks.values() for r in entry["records"]]
    assert len(seen)==len(set(seen))==379 and set(seen)==set(episodes)
    assert Counter(episodes[i]["split"] for i in seen)==dict(train=308,validation=71)
    record=dict(utc=now(),tasks=all_tasks,original_clean_only=True,physical_offset=1,stable_contact_steps=HOLDS,
                world_motion_m=MOVE,future_horizon=HORIZON,lead_frames=list(LEADS),
                source_sha256={str(f):sha(f) for f in files},
                scope="current original RGB index plus object pose and two true camera matrices; future contact is supervision only",
                no_rendered_images=True,no_policy_updates=True,holdout_not_opened=True)
    record["identity_sha256"]=digest(record)
    write(PLAN,record)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["source_sha256"].items())
    return p


def qualified(observed,stored,limits):
    dx=float(np.linalg.norm(observed[:3]-stored[:3]))
    dr=float((Rotation.from_rotvec(observed[3:6]).inv()*Rotation.from_rotvec(stored[3:6])).magnitude())
    dg=float(np.abs(observed[6:]-stored[6:]).max())
    return dx<=limits["max_position_metres"] and dr<=limits["max_rotation_radians"] and dg<=limits["max_gripper_metres"]


def episode(env,record,group,spec):
    from robosuite.utils.transform_utils import quat2axisangle

    xml=group.attrs["model_file"]
    xml=xml.decode() if isinstance(xml,bytes) else xml
    env.reset_from_xml_string(probe.relocated(xml,(probe.mine.VENDOR/"libero/libero").resolve()))
    states=group["states"][:]
    observed=np.c_[group["obs/ee_states"][:],group["obs/gripper_states"][:]]
    actions=group["actions"][:]
    path=ROOT/record["source_input"]
    assert sha(path)==record["source_input_sha256"]
    with np.load(path,allow_pickle=False) as proof:
        assert np.array_equal(actions[proof["raw_frames"]],proof["expert_actions"])
    n=len(states)
    assert len(actions)==n and observed.shape==(n,8)
    assert states.shape==(n,len(env.get_sim_state()))
    assert np.isfinite(states).all() and np.isfinite(observed).all()
    assert all(group[f"obs/{k}"].shape==(n,128,128,3) for k in probe.VIEWS)
    tracer=Trace(env)
    moving=[i for i,m in enumerate(tracer.movable) if m]
    camera=[env.sim.model.camera_name2id(name) for name in VIEWS]
    match=np.zeros(n-1,dtype=bool)
    xyz=np.empty((n-1,len(moving),3),dtype=np.float64)
    contact=np.zeros((n-1,len(moving)),dtype=np.uint8)
    for i in range(n-1):
        obs=env.set_init_state(states[i+1])
        same=np.r_[obs["robot0_eef_pos"],quat2axisangle(obs["robot0_eef_quat"].copy()),obs["robot0_gripper_qpos"]]
        match[i]=qualified(same,observed[i],spec["limits"])
        data=env.sim.data
        xyz[i]=data.body_xpos[[tracer.bodies[k] for k in moving]]
        pairs=[(data.contact[j].geom1,data.contact[j].geom2) for j in range(data.ncon)]
        contact[i]=touching(pairs,*tracer.finger_geoms,[tracer.targets[k] for k in moving])
    recovered=[]
    for j,target in enumerate(moving):
        bilateral=(contact[:,j]==3)&match
        edges=np.flatnonzero(bilateral&~np.r_[False,bilateral[:-1]])
        for start in edges:
            if start+HOLDS>len(bilateral) or not bilateral[start:start+HOLDS].all():
                continue
            stop=min(int(start)+HORIZON,len(match)-1)
            present=np.flatnonzero(match[start:stop+1])+start
            travel=np.linalg.norm(xyz[present,j]-xyz[start,j],axis=1)
            if not (travel>=MOVE).any():
                continue
            motion_step=int(present[np.argmax(travel>=MOVE)])
            for lead in LEADS:
                current=int(start)-lead
                if current<0 or not match[current] or bilateral[current]:
                    continue
                env.set_init_state(states[current+1])
                data=env.sim.data
                recovered.append(dict(current=current,lead=lead,contact_step=int(start),motion_step=motion_step,
                    target=tracer.names[target],world_point=xyz[current,j].tolist(),cameras=[
                       dict(name=name,position=data.cam_xpos[k].tolist(),rotation=data.cam_xmat[k].reshape(3,3).tolist(),
                            fovy=float(env.sim.model.cam_fovy[k])) for name,k in zip(VIEWS,camera,strict=True)]))
    # If multiple future targets share the same current/lead, require uniqueness.
    counts=Counter((r["current"],r["lead"]) for r in recovered)
    valid=[r for r in recovered if counts[r["current"],r["lead"]]==1]
    return dict(episode=record["episode"],split=record["split"],raw_demo=record["raw_demo"],total_frames=n-1,
        matched_frames=int(match.sum()),targets=[tracer.names[k] for k in moving],labels=valid,ambiguous=len(recovered)-len(valid))


def run(task):
    import h5py
    from simulator_logging import prepare_simulator_logging

    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    p=checked();spec=p["tasks"][str(task)]
    out=BASE/f"CPU_{os.environ['SLURM_JOB_ID']}_t{task}"
    out.mkdir()
    os.environ["LIBERO_CONFIG_PATH"]=str(ROOT/"phase1/configs/libero")
    sys.path.insert(0,str(probe.mine.VENDOR))
    prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv

    env=ControlEnv(spec["bddl"],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(0)
    env.reset()
    rows=[]
    try:
        with RangeFile(spec["url"],byte_limit=192*1024**2) as connection,h5py.File(connection,"r") as file:
            for r in spec["records"]:
                a=episode(env,r,file["data"][r["raw_demo"]],spec)
                rows.append(a)
                print("CLEAN_RAW_GRASP",task,a["episode"],a["matched_frames"],a["total_frames"],len(a["labels"]),flush=True)
            used=connection.downloaded
    finally:
        env.close()
    write(out/"completed.json",dict(utc=now(),task=task,plan=p["identity_sha256"],raw_bytes=used,rows=rows,
        original_clean_only=True,policy_updates=0,new_rollouts=0))


def audit(parent):
    p=checked();jobs=slurm(parent)
    assert set(jobs)==set(range(10))
    summary={}
    files={}
    seen=set()
    for t,j in jobs.items():
        f=BASE/f"CPU_{j}_t{t}/completed.json"
        q=read(f)
        assert q["task"]==t and q["plan"]==p["identity_sha256"] and q["original_clean_only"]
        assert q["policy_updates"]==q["new_rollouts"]==0
        counts={}
        rows=q["rows"]
        plan=p["tasks"][str(t)]["records"]
        assert [(r["episode"],r["split"]) for r in rows]==[(r["episode"],r["split"]) for r in plan]
        assert not (seen&{r["episode"] for r in rows})
        seen.update(r["episode"] for r in rows)
        for s in ("train","validation"):
            subset=[r for r in rows if r["split"]==s]
            counts[s]=dict(episodes=len(subset),matched_frames=sum(r["matched_frames"] for r in subset),
                total_frames=sum(r["total_frames"] for r in subset),episodes_with_labels=sum(bool(r["labels"]) for r in subset),
                labels=sum(len(r["labels"]) for r in subset),by_lead={str(lead):sum(
                    q["lead"]==lead for r in subset for q in r["labels"]) for lead in LEADS})
        summary[str(t)]=counts
        files[str(f)]=sha(f)
    assert len(seen)==379
    write(BASE/"verified.json",dict(utc=now(),plan=p["identity_sha256"],sources=files,
        original_clean_only=True,no_policy_updates=True,summary=summary))
    print(summary,flush=True)


if __name__=="__main__":
    g=ArgumentParser(description=__doc__)
    g.add_argument("stage",choices=("freeze","run","audit"))
    g.add_argument("value",nargs="?")
    a=g.parse_args()
    {"freeze":freeze,"run":lambda:run(int(a.value)),"audit":lambda:audit(a.value)}[a.stage]()
