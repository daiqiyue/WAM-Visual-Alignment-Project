"""Read archived policy videos to measure clean-only fixture-shape readout transfer."""
from argparse import ArgumentParser
from pathlib import Path
import os
import sys

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v33.evaluate import array_hash
from v121_adapter_interpolation import evaluation as reference
from v128_clean_motion_prior.retrieval import pose, motion
from v182_joint_object_localization.probe import ridge, predict, weight_by_episode
from v224_pose_surface_prior.paired_progress import ANCHOR, load_proofs
from v227_clean_metric_geometry.depth import read
from v265_clean_fixture_stage import mine
from v311_fixture_stage_visual_readout import readout
from v313_fixture_shape_readout.probe import cell_histogram

BASE=Path(__file__).resolve().parent
PLAN=BASE/"plan.json"
BRIDGE={3:8,9:2}
STRIDE=16


def freeze():
    assert not PLAN.exists()
    feature=readout.checked()
    pack=(readout.BASE/"submission.txt").read_text().splitlines()[0]
    inspected=readout.labels.slurm(pack)
    assert set(inspected)=={2,8}
    live,prior,proofs=load_proofs(ANCHOR.parent)
    _,protocol=reference.checked()
    p={r["case_id"]:r for r in protocol["cases"]}
    assert prior["protocol"]==protocol["identity_sha256"]
    assert len(live)==140
    previous=BASE.parent/"v266_fixture_ood_stage_audit/verified.json"
    expected=read(previous)["rows"]
    files={Path(__file__),BASE/"REPLAY_CPU.sbatch",BASE/"AUDIT_CPU.sbatch",readout.PLAN,previous,
           reference.MANIFEST,ROOT/"phase1/scripts/run_diagnostic.py",ROOT/"alignment/scripts/evaluate_plus.py",
           BASE.parent/"v313_fixture_shape_readout/verified.json",BASE.parent/"v313_fixture_shape_readout/probe.py"}
    only_train={}
    for task,job in inspected.items():
        path=readout.BASE/f"CPU_{job}_t{task}/completed.json"
        old=read(path)
        assert old["plan"]==feature["identity_sha256"] and sha(old["archive"])==old["archive_sha256"]
        only_train[str(task)]=str(path)
        files.add(path)
    rows=[]
    for key,r in live.items():
        if r["task_index"] not in BRIDGE:
            continue
        case=p[key]
        assert case["suite"]==r["suite"] and case["task_index"]==r["task_index"]
        folder=Path(r["metadata"]).parent
        assert sha(folder/"actions.npy")==r["executed_action_array_sha256"]
        bd=mine.VENDOR/"libero/libero"
        prefix=case["spec"]["base_task_name"]
        bddl=bd/"bddl_files/libero_10"/f"{prefix}.bddl"
        init=bd/"init_files/libero_10"/f"{prefix}.pruned_init"
        files.update((bddl,init,Path(r["metadata"]),Path(r["video"]),folder/"actions.npy",folder/"initial_sim_state.npy",
                      folder/"canonical_start_guard.json",Path(case["canonical_start_reference"])))
        rows.append(dict(case=case,reference=r,bddl=str(bddl),init=str(init),
                         goal_first=expected[key]["first"] if key in expected else None))
    assert len(rows)==28 and sum(r["case"]["suite"]=="plus" for r in rows)==24
    q=dict(utc=now(),source_case_protocol=protocol["identity_sha256"],rows=rows,fit_data=only_train,eval_stride=STRIDE,
           fitting_scope="only original clean train, fixed spatial gradient descriptor",
           evaluation_scope="28 old archived rollouts, known exposed development only, no additional scored actions",
           targets=("pending","gap"),sources={**proofs,**{str(f):sha(f) for f in files}})
    q["identity_sha256"]=digest(q)
    write(PLAN,q)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    return p


def design(states,prev,frames):
    f=np.asarray(frames)/520
    return np.c_[f,f**2,f**3,pose(states),motion(states,prev)]


def train(corpus,receipt):
    ab=read(receipt)
    assert sha(ab["archive"])==ab["archive_sha256"]
    keep=[i for i,r in enumerate(corpus) if r["split"]=="train"]
    es=[corpus[i]["episode"] for i in keep]
    assert len(set(es))==28
    y=np.asarray([[corpus[i]["post_placement_open"],corpus[i]["current_gap"]] for i in keep],dtype=float)
    with np.load(ab["archive"],allow_pickle=False) as a:
        base=design(a["states"][keep],a["past"][keep],[corpus[i]["raw_frame"] for i in keep])
        spatial=np.stack([cell_histogram(img) for img in a["images"][keep]])
    return [ridge(x,y,weight_by_episode(np.array(es)),.7) for x in (base,np.c_[base,spatial])]


def replay(entry, fitted):
    import imageio.v2 as imageio
    import torch
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    r,c=entry["reference"],entry["case"]
    folder=Path(r["metadata"]).parent
    state_file=folder/"initial_sim_state.npy"
    cmd=np.load(folder/"actions.npy",allow_pickle=False)
    initial=torch.load(entry["init"],map_location="cpu",weights_only=False)[r["init_state_id"]]
    assert cmd.shape==(r["steps"],7) and np.isfinite(cmd).all()
    env=ControlEnv(entry["bddl"],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    positions, states, gaps, goal=[],[],[],[]
    try:
        seed=r["policy_seed"]
        np.random.seed(seed);torch.manual_seed(seed);env.seed(seed);env.reset();env.set_init_state(initial)
        for _ in range(10):
            obs,_,_,_=env.step([0,0,0,0,0,0,-1])
        np.testing.assert_allclose(env.sim.get_state().flatten(),np.load(state_file,allow_pickle=False),rtol=0,atol=1e-10)
        targets=mine.predicates(env)
        place,close,joint,address,scale=targets
        for i in range(len(cmd)+1):
            pair=tuple(bool(env.env._eval_predicate(g)) for g in (place,close))
            state=np.r_[obs["robot0_eef_pos"],quat2axisangle(obs["robot0_eef_quat"].copy()),obs["robot0_gripper_qpos"]].astype(np.float32)
            goal.append(pair);states.append(state)
            gaps.append(float(abs(env.sim.data.qpos[address])/scale))
            if i<len(cmd):
                obs,_,done,_=env.step(cmd[i].tolist())
                if done:
                    assert i==len(cmd)-1
        assert bool(env.check_success())==bool(r["success"])
    finally:
        env.close()
    guard=read(c["canonical_start_reference"])
    assert array_hash(states[0])==guard["proprio_sha256"]
    first=dict(zip(("in","close"),(next((i for i,g in enumerate(goal) if g[k]),None) for k in (0,1)),strict=True))
    if entry["goal_first"] is not None:
        assert first==entry["goal_first"]
    wanted=list(range(8,len(cmd),STRIDE))
    thumbnails=[]
    with imageio.get_reader(r["video"],ffmpeg_params=["-threads","1"]) as video:
        wanted_set=set(wanted)
        seen=0
        for i,frame in enumerate(video):
            seen+=1
            if i in wanted_set:
                assert frame.ndim==3 and frame.shape[1]==2*frame.shape[0] and frame.shape[2]==3
                thumbnails.append(cell_histogram(frame[:,:frame.shape[1]//2]))
        assert seen==r["steps"]
    assert len(wanted)==len(thumbnails)>0
    states=np.asarray(states)
    base=design(states[wanted],states[np.array(wanted)-8],wanted)
    out=np.array([predict(x,v).clip(0,1) for x,v in zip((base,np.c_[base,np.stack(thumbnails)]),fitted,strict=True)])
    truth=np.array([[goal[i][0] and not goal[i][1],gaps[i]] for i in wanted])
    return dict(case_id=r["case_id"],suite=r["suite"],category=r["category"],task=r["task_index"],
        same_scores=True,frames=wanted,truth=truth.tolist(),baseline=out[0].tolist(),shape=out[1].tolist())


def run(i):
    from simulator_logging import prepare_simulator_logging

    p=checked()
    f=readout.checked()
    out=BASE/f"CPU_{os.environ['SLURM_JOB_ID']}_{i}"
    out.mkdir()
    os.environ["LIBERO_CONFIG_PATH"]=str(ROOT/"phase1/configs/libero")
    sys.path.insert(0,str(mine.VENDOR))
    prepare_simulator_logging(out)
    fit={task:train(f["tasks"][str(raw)]["samples"],p["fit_data"][str(raw)]) for task,raw in BRIDGE.items()}
    rows=[]
    for r in p["rows"][i::4]:
        result=replay(r,fit[r["reference"]["task_index"]])
        rows.append(result)
        print("ARCHIVED_DESCRIPTOR_ONLY",result["case_id"],len(result["frames"]),flush=True)
    write(out/"completed.json",dict(utc=now(),plan=p["identity_sha256"],shard=i,rows=rows,no_new_scored_rollouts=True))


def audit(parent):
    p=checked()
    jobs=readout.labels.slurm(parent)
    assert set(jobs)==set(range(4))
    sources, rows={},[]
    for i,j in jobs.items():
        path=BASE/f"CPU_{j}_{i}/completed.json"; a=read(path)
        assert a["plan"]==p["identity_sha256"] and a["shard"]==i and a["no_new_scored_rollouts"]
        assert [r["case_id"] for r in a["rows"]]==[r["reference"]["case_id"] for r in p["rows"][i::4]]
        assert all(r["same_scores"] for r in a["rows"])
        sources[str(path)]=sha(path)
        rows.extend(a["rows"])
    assert len(rows)==len({r["case_id"] for r in rows})==28
    metrics={}
    for task in BRIDGE:
        metrics[str(task)]={}
        for cohort in ("Clean","OOD","Light Conditions","Background Textures","Sensor Noise"):
            group=[r for r in rows if r["task"]==task and (r["category"]==cohort or (r["suite"]=="plus" and cohort=="OOD"))]
            arrays=[]
            for r in group:
                both=np.asarray([r["baseline"],r["shape"]])
                err=both-np.asarray(r["truth"])[None]
                combined=np.stack((np.square(err[:,:,0]),np.abs(err[:,:,1])),axis=-1)
                arrays.append(combined.mean(1))
            values=np.asarray(arrays)
            assert values.shape==(len(group),2,2)
            metrics[str(task)][cohort]=dict(cases=len(group),windows=sum(len(r["frames"]) for r in group),
               pending_cases=sum(any(x[0] for x in r["truth"]) for r in group),
               baseline=values[:,0].mean(0).tolist(),shape=values[:,1].mean(0).tolist())
    write(BASE/"verified.json",dict(utc=now(),plan=p["identity_sha256"],cases=len(rows),
        targets=["pending Brier","gap MAE"],fit_clean_only=True,new_policy_scores=0,sources=sources,metrics=metrics,rows=rows))
    print(metrics,flush=True)


if __name__=="__main__":
    q=ArgumentParser(description=__doc__)
    q.add_argument("stage",choices=("freeze","run","audit"))
    q.add_argument("key",nargs="?")
    a=q.parse_args()
    {"freeze":freeze,"run":lambda:run(int(a.key)),"audit":lambda:audit(a.key)}[a.stage]()
