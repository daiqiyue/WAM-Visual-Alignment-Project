"""Read receiver-relative location supervision at clean local-video timestamps."""
from argparse import ArgumentParser
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np

from clean_phase_recovery import DATA, prepare_episode
from continue_native import HERE, ROOT, filehash, read, write
from phase_supervision import collect, unpack

LOCK=HERE/"phase_visual_raw_lock.json"
OLD=HERE/"phase_visual_lock.json"
VIEWS=("image","wrist_image")


def freeze():
    lock=read(OLD)
    assert all(filehash(p)==h for p,h in lock["files"].items())
    files=(Path(__file__).resolve(),HERE/"phase_visual_raw.md",HERE/"phase_visual_raw.sbatch",
           HERE/"phase_visual_training.md",HERE/"phase_visual_extract_raw.py",HERE/"phase_visual_extract.sbatch",
           OLD,HERE/"phase-visual-labels-7734538.log",HERE/"phase_visual_7734538_0.log")
    lock["files"].update({str(p):filehash(p) for p in files})
    lock["frames_every"]=16
    lock["camera_sources"]=["obs/agentview_rgb","obs/eye_in_hand_rgb"]
    lock["prior_registration_job_failed"]=7734538
    write(LOCK,lock)


def fold(task,out):
    import h5py
    from research_week_20261204.scene_visual.validate import RangeFile, prepare_simulator_logging
    from v318_original_grasp_events import labels
    from v149_background_contact_replay.replay import Trace
    from robosuite.utils.transform_utils import quat2axisangle

    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    lock=read(LOCK)
    # Each label job verifies the data it actually uses. Model files are checked at feature extraction.
    assert filehash(DATA)==lock["files"][str(DATA)]
    spec=labels.checked()["tasks"][str(task)]
    eligible={int(e):r for e,r in lock["cases"].items() if r["task"]==task}
    validation_path=next(Path(p) for p in lock["files"] if p.endswith(f"phase_validation_7734439_{task}.json"))
    assert filehash(validation_path)==lock["files"][str(validation_path)]
    rows={r["episode"]:r for r in read(validation_path)["rows"] if r["previously_qualified"]}
    for row,sources in collect(7734195,7734165):
        if row["task"]==task:
            assert all(h==lock["files"][p] for p,h in sources.items())
            rows[row["episode"]]=row
    assert set(rows)==set(eligible)
    vendor=Path(labels.probe.mine.VENDOR)
    sys.path.insert(0,str(vendor))
    os.environ["LIBERO_CONFIG_PATH"]=str(ROOT/"phase1/configs/libero")
    prepare_simulator_logging(out.with_suffix(".sim"))
    from libero.libero.envs.env_wrapper import ControlEnv

    env=ControlEnv(spec["bddl"],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(7)
    env.reset()
    output=[]
    images={}
    discarded=0
    try:
        with RangeFile(spec["url"],byte_limit=1536*1024**2) as source,h5py.File(source,"r") as database:
            for episode,item in sorted(eligible.items()):
                clips=database["data"][item["raw_demo"]]
                states=clips["states"][:]
                stand=ROOT/item["source_input"]
                assert filehash(stand)==item["source_input_sha256"]
                with np.load(stand,allow_pickle=False) as info:
                    raw_indices=info["raw_frames"]
                    commands=info["expert_actions"]
                np.testing.assert_array_equal(clips["actions"][:][raw_indices],commands)
                pose=np.c_[clips["obs/ee_states"][:],clips["obs/gripper_states"][:]]
                n=len(states)
                assert pose.shape==(n,8) and np.isfinite(pose).all()
                prepare_episode(env,clips.attrs["model_file"],vendor)
                trace=Trace(env)
                goals=rows[episode]["events"]
                lab={tuple(r["goal"]):unpack(r["runs"],n-1) for r in goals}
                assert len(lab)>0 and all(list(goal) in trace.goals for goal in lab)
                entity=env.env.object_states_dict
                indices=[]
                for raw in range(0,n-1,lock["frames_every"]):
                    frame=raw
                    assert raw+1<n
                    obs=env.set_init_state(states[raw+1])
                    wrist=np.r_[obs["robot0_eef_pos"],quat2axisangle(obs["robot0_eef_quat"].copy()),obs["robot0_gripper_qpos"]]
                    good=bool(labels.qualified(wrist,pose[frame],spec["limits"]))
                    label_valid,={bool(m[raw][0]) for m in lab.values()}
                    assert good==label_valid
                    if not good:
                        discarded+=1
                        continue
                    indices.append(frame)
                    for goal,m in lab.items():
                        assert m[raw,0]==1
                        attained=bool(m[raw,1])
                        detached=attained and m[raw,2]==0
                        subject=np.asarray(entity[goal[1]].get_geom_state()["pos"])
                        receiver=np.asarray(entity[goal[2]].get_geom_state()["pos"])
                        assert subject.shape==receiver.shape==(3,)
                        assert np.isfinite(subject).all() and np.isfinite(receiver).all()
                        output.append(dict(task=task,episode=episode,frame=frame,raw=raw,role=list(goal),
                                           pose=pose[frame].tolist(),attained=attained,detached=bool(detached),
                                           subject=subject.tolist(),receiver=receiver.tolist()))
                cameras=[]
                for camera in lock["camera_sources"]:
                    values=clips[camera]
                    assert values.shape==(n,128,128,3) and values.dtype==np.uint8
                    cameras.append(np.ascontiguousarray(values[indices][:,::-1,::-1]))
                images[f"e{episode}_frames"]=np.array(indices,dtype=np.int32)
                images[f"e{episode}_images"]=np.stack(cameras,axis=1)
                print("REGISTERED",task,episode,len(indices),source.downloaded,flush=True)
            downloaded=source.downloaded
    finally:
        env.close()
    assert {x["episode"] for x in output}==set(eligible)
    bank=out.with_suffix(".npz")
    with NamedTemporaryFile(dir=bank.parent,suffix=".npz",delete=False) as scratch:
        temporary=Path(scratch.name)
        try:
            np.savez_compressed(scratch,**images)
            scratch.flush()
            os.link(temporary,bank)
        finally:
            temporary.unlink()
    write(out,dict(task=task,rows=output,discarded=discarded,lock=filehash(LOCK),plus_inputs=0,
                   downloaded=downloaded,images=str(bank),images_sha256=filehash(bank)))



if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--task",type=int)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.freeze:
        freeze()
    else:
        fold(a.task,a.out)
