"""Read receiver-relative location supervision at clean local-video timestamps."""
from argparse import ArgumentParser
import os
from pathlib import Path
import sys

import numpy as np

from clean_phase_recovery import DATA, prepare_episode
from continue_native import HERE, ROOT, filehash, read, write
from phase_supervision import collect, unpack

LOCK=HERE/"phase_visual_lock.json"
VIEWS=("image","wrist_image")


def freeze():
    original=read(ROOT/"dataset_split_v3.json")["episodes"]
    split={r["episode_index"]:r for r in original}
    train={e for e,r in split.items() if r["split"]=="train"}
    valid={int(i) for i in read(HERE/"clean_phase_validation_lock.json")["registered"]}
    assert len(train)==308 and len(valid)==70 and not train&valid
    spec=read(DATA)
    assert spec["original_clean_only"]
    files=[Path(__file__).resolve(),HERE/"phase_visual.md",HERE/"phase_visual_labels.sbatch",DATA,
           ROOT/"dataset_split_v3.json",HERE/"clean_phase_validation_verified.json",
           HERE/"clean_phase_supervision_receipt.json",HERE/"clean_phase_validation_lock.json"]
    proof=read(HERE/"clean_phase_validation_verified.json")
    files.extend(map(Path,proof["inputs"]))
    train_receipt=read(HERE/"clean_phase_supervision_receipt.json")
    files.extend(map(Path,train_receipt["sources"]))
    teacher=ROOT/"alignment/assets/facebook/dinov2-with-registers-base"
    files.extend(teacher/p for p in ("model.safetensors","config.json","preprocessor_config.json"))
    cases={}
    for task,item in spec["tasks"].items():
        for row in item["records"]:
            e=row["episode"]
            if e in train|valid:
                assert split[e]["task_index"]==int(task) and split[e]["split"]==row["split"]
                assert set(row["existing_videos"])==set(VIEWS)
                cases[str(e)]=dict(row,task=int(task))
    assert len(cases)==378
    write(LOCK,dict(cases=cases,teacher=str(teacher),files={str(p):filehash(p) for p in files},
                    frames_every=8,raw_offset=1,protected_cases_read=0,plus_inputs=0))


def roundtrip(past,raw_count,local,tolerance):
    assert local.ndim==2 and local.shape[1]==8 and past.ndim==1
    assert len(local)==len(past) and np.all(np.diff(past)>0)
    assert past[0]>=0 and past[-1]<raw_count
    assert np.isfinite(local).all()
    assert tolerance["max_position_metres"]<.02


def fold(task,out):
    import h5py
    import pyarrow.parquet as pq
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
    discarded=0
    try:
        with RangeFile(spec["url"],byte_limit=384*1024**2) as source,h5py.File(source,"r") as database:
            for episode,item in sorted(eligible.items()):
                clips=database["data"][item["raw_demo"]]
                states=clips["states"][:]
                stand=ROOT/item["source_input"]
                parquet=ROOT/item["original_parquet"]
                assert filehash(stand)==item["source_input_sha256"]
                assert filehash(parquet)==item["parquet_sha256"]
                with np.load(stand,allow_pickle=False) as info:
                    raw_indices=info["raw_frames"]
                    commands=info["expert_actions"]
                frame_data=pq.read_table(parquet,columns=["frame_index","observation.state","action"])
                pose=np.array(frame_data["observation.state"].to_pylist())
                n=len(states)
                roundtrip(raw_indices,n,pose,spec["limits"])
                np.testing.assert_array_equal(frame_data["frame_index"].to_numpy(),np.arange(len(pose)))
                saved=np.array(frame_data["action"].to_pylist())
                adjusted=commands.copy()
                adjusted[:,6]=(1-adjusted[:,6])/2
                np.testing.assert_allclose(saved,adjusted,rtol=0,atol=1e-6)
                np.testing.assert_array_equal(clips["actions"][:][raw_indices],commands)
                raw_wrist=np.c_[clips["obs/ee_states"][:],clips["obs/gripper_states"][:]]
                np.testing.assert_allclose(raw_wrist[raw_indices],pose,atol=2e-6,rtol=0)

                prepare_episode(env,clips.attrs["model_file"],vendor)
                trace=Trace(env)
                goals=rows[episode]["events"]
                lab={tuple(r["goal"]):unpack(r["runs"],n-1) for r in goals}
                assert len(lab)>0 and all(list(goal) in trace.goals for goal in lab)
                entity=env.env.object_states_dict
                for frame in range(0,len(pose),lock["frames_every"]):
                    raw=int(raw_indices[frame])
                    if raw==n-1:
                        discarded+=1
                        continue
                    assert raw+1<n
                    obs=env.set_init_state(states[raw+1])
                    wrist=np.r_[obs["robot0_eef_pos"],quat2axisangle(obs["robot0_eef_quat"].copy()),obs["robot0_gripper_qpos"]]
                    good=bool(labels.qualified(wrist,pose[frame],spec["limits"]))
                    label_valid,={bool(m[raw][0]) for m in lab.values()}
                    assert good==label_valid
                    if not good:
                        discarded+=1
                        continue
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
                print("REGISTERED",task,episode,len(pose),flush=True)
    finally:
        env.close()
    assert {x["episode"] for x in output}==set(eligible)
    write(out,dict(task=task,rows=output,discarded=discarded,lock=filehash(LOCK),plus_inputs=0))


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
