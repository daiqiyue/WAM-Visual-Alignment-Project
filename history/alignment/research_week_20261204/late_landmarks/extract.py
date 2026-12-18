"""Extract late geometry labels and compact current DINO grids from original clean data."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import sys

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..residual_goal_readout import extract as goal, recover

HERE = Path(__file__).resolve().parent
LOCK = HERE/"lock.json"
FIT = goal.HERE/"fit_CPU_7606870/verified.json"


def select(rows, movable):
    frames = defaultdict(list)
    for r in rows:
        frames[r["frame"]].append(r)
    stages = defaultdict(list)
    for i, group in sorted(frames.items()):
        names = sorted({r["role"].split("/")[1] for r in group if not r["label"]
                        and r["role"].startswith(("in/","on/")) and r["role"].split("/")[1] in movable})
        if names:
            stage = "partial" if any(r["label"] for r in group) else "early"
            stages[stage].append((i,names,group))
    return {stage:things[len(things)//(2 if stage=="partial" else 3)] for stage,things in stages.items()}


def freeze():
    earlier = read(FIT)
    bank = goal.locked()
    assert earlier["episodes"] == {"train":308,"validation":70}
    assert earlier["plus_training_inputs"] == earlier["policy_rollouts"] == 0
    paths = [Path(__file__), HERE/"protocol.md", HERE/"GPU.sbatch", HERE/"fit.py", HERE/"FIT.sbatch",
             FIT, goal.LOCK, goal.SCENE, goal.KNOWN_VALIDATION, Path(recover.__file__)]
    scene = read(goal.SCENE)
    selection = {}
    for file,digest in earlier["sources"].items():
        receipt = Path(file)
        assert sha(receipt) == digest
        proof = read(receipt)
        path = receipt.with_name("timesteps.json")
        assert sha(path) == proof["assets"][str(path)]
        paths.extend([receipt,path])
        t = str(proof["task"])
        movable = {r["name"] for r in scene[t] if not r["fixed"]}
        groups = defaultdict(list)
        for r in read(path):
            groups[r["episode"]].append(r)
        records = []
        for spec in bank["tasks"][t]["records"]:
            stages = select(groups[spec["episode"]], movable)
            records.append(dict(episode=spec["episode"],split=spec["split"],raw_demo=spec["raw_demo"], stages=stages))
        selection[t] = records
    counts = {name:sum(len(r["stages"]) for rows in selection.values() for r in rows if r["split"]==name)
              for name in ("train","validation")}
    assert set(selection) == {str(t) for t in range(10)}
    write(LOCK, dict(sources={str(p):sha(p) for p in paths}, records=selection, counts=counts,
                     original_clean_only=True, plus_training_inputs=0))
    print("Locked original clean samples", counts, flush=True)


def locked():
    plan = read(LOCK)
    assert plan["original_clean_only"] and plan["plus_training_inputs"] == 0
    assert all(sha(Path(p)) == h for p,h in plan["sources"].items())
    return plan


def verify_frame(env, raw, camera_encoder, frame, names, group, labels):
    from robosuite.utils.transform_utils import quat2axisangle
    from ..grasp_offset_transfer.visual_fit import sha_frame

    observation = env.set_init_state(raw["states"][frame+1])
    pose = np.r_[raw["obs/ee_states"][frame],raw["obs/gripper_states"][frame]].astype(np.float32)
    actual = np.r_[observation["robot0_eef_pos"],quat2axisangle(observation["robot0_eef_quat"].copy()),
                  observation["robot0_gripper_qpos"]]
    assert labels.qualified(actual,pose,labels.limit)
    rgb = goal.raw_rgb(raw,frame)
    tag = sha_frame(np.stack(rgb),pose)
    for row in group:
        target = tuple(row["role"].split("/"))
        assert row["rgb_sha256"] == tag and row["state"] == frame+1
        assert bool(env.env._eval_predicate(target)) == bool(row["label"])
    xyz = [np.asarray(env.env.object_states_dict[name].get_geom_state()["pos"]).copy().tolist() for name in names]
    return dict(frame=frame, pose=pose.tolist(), targets=dict(zip(names,xyz,strict=True)), observation_sha256=tag), camera_encoder.grid(rgb)


def extract(task):
    import h5py
    from types import SimpleNamespace
    from ..grasp_offset_transfer.visual_fit import Vision, setup
    from ..scene_visual.validate import labels, prepare_simulator_logging

    plan = locked()
    baseline = goal.locked()["tasks"][str(task)]
    recover.WIDTH=512*1024
    allocation = setup()
    root = HERE/f"task_{task}_GPU_{allocation['JobId']}"
    root.mkdir()
    prepare_simulator_logging(root)
    cache = HERE/"clean_cache"/sha(LOCK)/str(task)
    cache.mkdir(parents=True,exist_ok=True)
    encoder = Vision()
    validation = SimpleNamespace(qualified=labels.qualified,limit=baseline["limits"])
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    os.environ["LIBERO_CONFIG_PATH"] = str(labels.ROOT/"phase1/configs/libero")
    from libero.libero.envs import env_wrapper

    env = env_wrapper.ControlEnv(bddl_file_name=baseline["bddl"],has_renderer=False,
                                  has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(7)
    results, grids = [],[]
    try:
        with recover.RecoverableRange(baseline["url"],byte_limit=1280*1024**2) as stream,h5py.File(stream,"r") as h5:
            for row in sorted(plan["records"][str(task)],key=lambda r:r["episode"]):
                if not row["stages"]:
                    continue
                e = row["episode"]
                part = cache/str(e)
                if not part.exists():
                    g = h5["data"][row["raw_demo"]]
                    xml = g.attrs["model_file"]
                    if isinstance(xml,bytes):
                        xml=xml.decode()
                    env.reset_from_xml_string(labels.probe.relocated(xml,labels.probe.mine.VENDOR/"libero/libero"))
                    evidence,pixels=[],[]
                    for stage,(frame,names,group) in row["stages"].items():
                        result,grid = verify_frame(env,g,encoder,frame,names,group,validation)
                        evidence.append(dict(result,episode=e,split=row["split"],stage=stage,task=task))
                        pixels.append(grid)
                    with TemporaryDirectory(dir=cache) as reserve:
                        tmp=Path(reserve)
                        np.save(tmp/"grids.npy",np.asarray(pixels,dtype=np.float16),allow_pickle=False)
                        write(tmp/"rows.json",evidence)
                        write(tmp/"sha.json",{f.name:sha(f) for f in tmp.iterdir()})
                        os.rename(tmp,part)
                assert all(sha(part/f)==h for f,h in read(part/"sha.json").items())
                subset=read(part/"rows.json")
                assert {x["stage"] for x in subset} == row["stages"].keys()
                results.extend(subset)
                grids.extend(np.load(part/"grids.npy",allow_pickle=False))
                print("Verified original clean current-landmark frames",task,e,len(subset),stream.downloaded,flush=True)
            downloaded=stream.downloaded
    finally:
        env.close()
    np.savez_compressed(root/"grids.npz",grids=np.asarray(grids,dtype=np.float16))
    write(root/"rows.json",results)
    write(root/"verified.json",dict(lock=sha(LOCK),task=task,plus_training_inputs=0,frames=len(results),
          downloaded=downloaded,assets={name:sha(root/name) for name in ("grids.npz","rows.json")}))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","extract"))
    p.add_argument("task",type=int,nargs="?")
    a=p.parse_args()
    freeze() if a.mode=="freeze" else extract(a.task)
