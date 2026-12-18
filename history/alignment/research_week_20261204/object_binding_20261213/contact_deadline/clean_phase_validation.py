"""Register the independent clean observation labels using the existing physics audit."""
from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np

from clean_phase_panel import observe
from clean_phase_recovery import BANK, DATA, prepare_episode
from continue_native import HERE, ROOT, filehash, read, write
from phase_supervision import HORIZONS, PACKET, persistence, unpack

LOCK = HERE/"clean_phase_validation_lock.json"


def freeze():
    assert not LOCK.exists() and read(DATA)["original_clean_only"]
    original = read(ROOT/"dataset_split_v3.json")["episodes"]
    valid = {r["episode_index"]:r["task_index"] for r in original if r["split"]=="validation"}
    registered = {}
    for task in range(10):
        prior = read(BANK/f"task_{task}"/"verified.json")
        assert not set(prior["train_ids"]) & valid.keys()
        assert all(valid[e]==task for e in prior["val_ids"])
        registered.update({e:task for e in prior["val_ids"]})
    assert len(valid)==71 and len(registered)==70
    files = (Path(__file__).resolve(),HERE/"clean_phase_validation.md",HERE/"clean_phase_validation.sbatch",
             HERE/"clean_phase_panel.py",HERE/"phase_supervision.py",HERE/"clean_phase_recovery.py",
             DATA,ROOT/"dataset_split_v3.json",*(BANK/f"task_{t}"/"verified.json" for t in range(10)))
    write(LOCK,dict(validation=valid,registered=registered,files={str(p):filehash(p) for p in files},plus_inputs=0))


def fold(task,out):
    import h5py
    from research_week_20261204.scene_visual.validate import RangeFile, prepare_simulator_logging
    from v318_original_grasp_events import labels

    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    lock=read(LOCK)
    assert all(filehash(Path(p))==h for p,h in lock["files"].items())
    selected={int(e) for e,t in lock["validation"].items() if t==task}
    spec=labels.checked()["tasks"][str(task)]
    vendor=Path(labels.probe.mine.VENDOR)
    sys.path.insert(0,str(vendor))
    os.environ["LIBERO_CONFIG_PATH"]=str(ROOT/"phase1/configs/libero")
    prepare_simulator_logging(out.with_suffix(".sim"))
    from libero.libero.envs.env_wrapper import ControlEnv

    env=ControlEnv(spec["bddl"],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(7)
    env.reset()
    rows=[]
    try:
        with RangeFile(spec["url"],byte_limit=384*1024**2) as source,h5py.File(source,"r") as data:
            for record in spec["records"]:
                episode=record["episode"]
                if episode not in selected:
                    continue
                assert record["split"]=="validation"
                group=data["data"][record["raw_demo"]]
                states=group["states"][:]
                pose=np.c_[group["obs/ee_states"][:],group["obs/gripper_states"][:]].astype(np.float32)
                proof=ROOT/record["source_input"]
                assert filehash(proof)==record["source_input_sha256"]
                with np.load(proof,allow_pickle=False) as registered:
                    np.testing.assert_array_equal(group["actions"][:][registered["raw_frames"]],registered["expert_actions"])
                assert len(states)==len(pose)>1 and np.isfinite(pose).all()
                prepare_episode(env,group.attrs["model_file"],vendor)
                value=observe(env,states,pose[:-1],spec["limits"])
                rows.append(dict(episode=episode,task=task,previously_qualified=str(episode) in lock["registered"],**value))
                print("VALIDATION",task,episode,value["qualified_frames"],value["sampled_frames"],flush=True)
    finally:
        env.close()
    assert len(rows)==len(selected) and {r["episode"] for r in rows}==selected
    write(out,dict(rows=rows,lock=filehash(LOCK),plus_inputs=0))


def summarize(job):
    lock=read(LOCK)
    paths=[HERE/f"phase_validation_{job}_{t}.json" for t in range(10)]
    parts=[read(path) for path in paths]
    assert all(d["lock"]==filehash(LOCK) and d["plus_inputs"]==0 for d in parts)
    episodes=[row for data in parts for row in data["rows"]]
    assert len(episodes)==71 and {row["episode"] for row in episodes}=={int(e) for e in lock["validation"]}
    groups={}
    for k,rows in (("previously_qualified",[r for r in episodes if r["previously_qualified"]]),
                   ("extra_original_assignment",[r for r in episodes if not r["previously_qualified"]])):
        count=Counter()
        failure_episodes={h:set() for h in HORIZONS}
        for episode in rows:
            n=episode["sampled_frames"]
            for event in episode["events"]:
                states=unpack(event["runs"],n)
                for t in range(0,n,PACKET):
                    valid,attained,contact=states[t]
                    if not valid:
                        continue
                    count["decisions"]+=1
                    count["attained"]+=bool(attained)
                    count["currently_detached"]+=bool(attained and not contact)
                    if not attained or contact:
                        continue
                    for h in HORIZONS:
                        p=persistence(states,t,h)
                        name="censored" if p is None else "kept" if p else "lost"
                        count[f"{h}/{name}"]+=1
                        if p is False:
                            failure_episodes[h].add(episode["episode"])
        groups[k]=dict(episodes=len(rows),states=sum(r["sampled_frames"] for r in rows),
                       state_pose_parity=sum(r["qualified_frames"] for r in rows),
                       sampled_labels=dict(count),episodes_with_loss={h:len(x) for h,x in failure_episodes.items()})
    result=dict(groups=groups,job=job,additional_training_episodes=0,protected_cases_read=0,plus_inputs=0,
                inputs={str(p):filehash(p) for p in paths},lock=filehash(LOCK))
    write(HERE/"clean_phase_validation_verified.json",result)
    print(groups,flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--task",type=int)
    p.add_argument("--out",type=Path)
    p.add_argument("--report",type=int)
    a=p.parse_args()
    if a.freeze:
        freeze()
    elif a.report is not None:
        summarize(a.report)
    else:
        fold(a.task,a.out)
