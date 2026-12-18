"""Check same-source late fixture state and raw RGB using each clean demo's model XML."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from v33.common import ROOT, digest, now, sha, write
from v150_clean_demo_physics.range_h5 import RangeFile
from v227_clean_metric_geometry.depth import read
from v265_clean_fixture_stage import mine
from v271_original_fixture_states import verify as previous

BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"
VIEWS = ("agentview_rgb","eye_in_hand_rgb")
LIMIT = 96*1024**2


def freeze():
    assert not PLAN.exists()
    p=read(previous.PLAN)
    assert p["original_clean_only"] and all(sha(f)==h for f,h in p["sources"].items())
    verified=ROOT/"dataset_split_v3.json"
    split={r["episode_index"]:r["split"] for r in read(verified)["episodes"]}
    for task,item in p["tasks"].items():
        assert len(item["cases"])==4
        assert all(split[r["episode"]]==r["split"] for r in item["cases"])
    files=(Path(__file__),BASE/"CPU.sbatch",previous.PLAN,verified,Path(mine.__file__),
           ROOT/"phase1/vendor/LIBERO/scripts/create_dataset.py")
    locked=dict(utc=now(),original_clean_only=True,source_sha256={str(f):sha(f) for f in files},
                tasks=p["tasks"],raw_offsets=[0,1],raw_late_stride=4,raw_late_extent=64,
                image_reads="exact two HDF5 cameras only for matched same-file pairs; bytes not retained",
                byte_limit_per_task=LIMIT,rebuilt_or_augmented_images=False,new_updates=0,new_policy_rollouts=0,
                compare_using="true model XML vs default BDDL, ordered offsets from original data generator")
    locked["identity_sha256"]=digest(locked)
    write(PLAN,locked)


def relocated(text,libero_dir):
    from libero.libero.utils.utils import postprocess_model_xml

    xml=ET.fromstring(postprocess_model_xml(text,{}))
    for item in xml.findall("./asset/*"):
        file=item.get("file")
        if not file or Path(file).exists():
            continue
        parts=Path(file).parts
        if "assets" in parts:
            index=max(i for i,s in enumerate(parts) if s=="assets")
            new=(libero_dir/"assets"/Path(*parts[index+1:])).resolve()
            if new.is_relative_to(libero_dir/"assets") and new.is_file():
                item.set("file",str(new))
                continue
        if Path(file).is_absolute():
            raise FileNotFoundError(f"Cannot resolve official XML asset {Path(file).name}")
    return ET.tostring(xml,encoding="unicode")


def measurement(env,group,indices,limits,xyz,grip):
    from robosuite.utils.transform_utils import quat2axisangle

    states=group["states"][:]
    n=len(group["actions"])
    assert states.shape==(n,len(env.get_sim_state())) and xyz.shape==(n,6) and grip.shape==(n,2)
    assert np.isfinite(states).all() and np.isfinite(xyz).all() and np.isfinite(grip).all()
    place,close,joint,address,scale=mine.predicates(env)
    measurements=[]
    for i in indices:
        row=dict(raw_frame=i,offsets={})
        for offset in (0,1):
            obs=env.set_init_state(states[i+offset])
            dx=float(np.linalg.norm(obs["robot0_eef_pos"]-xyz[i,:3]))
            dr=float((Rotation.from_rotvec(quat2axisangle(obs["robot0_eef_quat"].copy())).inv()
                      * Rotation.from_rotvec(xyz[i,3:])).magnitude())
            dg=float(np.abs(obs["robot0_gripper_qpos"]-grip[i]).max())
            good=(dx<=limits["max_position_metres"] and dr<=limits["max_rotation_radians"]
                  and dg<=limits["max_gripper_metres"])
            row["offsets"][str(offset)]=dict(dx_m=dx,dr_rad=dr,gripper_m=dg,matched=good,
                   placed=bool(env.env._eval_predicate(place)),closed=bool(env.env._eval_predicate(close)),
                   joint_gap=float(abs(env.sim.data.qpos[address])/scale))
        measurements.append(row)
    return joint,measurements


def run(task):
    import h5py
    from simulator_logging import prepare_simulator_logging

    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["source_sha256"].items()) and p["original_clean_only"]
    item=p["tasks"][str(task)]
    out=BASE/f"CPU_{os.environ['SLURM_JOB_ID']}_{task}"
    out.mkdir()
    os.environ["LIBERO_CONFIG_PATH"]=str(ROOT/"phase1/configs/libero")
    sys.path.insert(0,str(mine.VENDOR))
    prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv

    def make_env():
        env=ControlEnv(item["bddl"],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
        env.seed(0)
        env.reset()
        return env

    results=[]
    with RangeFile(item["url"],byte_limit=LIMIT) as connection,h5py.File(connection,"r") as f:
        for e in item["cases"]:
            group=f["data"][e["raw_demo"]]
            xyz,grip=(group[f"obs/{field}"][:] for field in ("ee_states","gripper_states"))
            n=len(group["actions"])
            indices=list(range(n-64,n-1,4))
            assert len(indices)==16 and all(group[f"obs/{v}"].shape[0]==n for v in VIEWS)
            path=ROOT/e["source_input"]
            assert sha(path)==e["source_input_sha256"]
            with np.load(path,allow_pickle=False) as old:
                assert np.array_equal(group["actions"][:][old["raw_frames"]],old["expert_actions"])
            models={}
            for model in ("bddl_default","recorded_demo_xml"):
                env=make_env()
                try:
                    if model=="recorded_demo_xml":
                        raw=group.attrs["model_file"]
                        raw=raw.decode() if isinstance(raw,bytes) else raw
                        fixed=relocated(raw,(mine.VENDOR/"libero/libero").resolve())
                        env.reset_from_xml_string(fixed)
                    joint,rows=measurement(env,group,indices,item["admission"],xyz,grip)
                    models[model]=dict(joint=joint,rows=rows)
                finally:
                    env.close()
            if any(v["matched"] for r in models["recorded_demo_xml"]["rows"] for v in r["offsets"].values()):
                for r in models["recorded_demo_xml"]["rows"]:
                    if any(v["matched"] for v in r["offsets"].values()):
                        r["raw_rgb_sha256"]={}
                        for v in VIEWS:
                            img=group[f"obs/{v}"][r["raw_frame"]]
                            assert img.ndim==3 and img.shape[-1]==3 and img.dtype==np.uint8
                            r["raw_rgb_sha256"][v]=sha256(img.tobytes()).hexdigest()
            results.append(dict(episode=e["episode"],split=e["split"],raw_demo=e["raw_demo"],models=models))
            write(out/"progress.json",dict(task=task,episodes_ready=len(results),bytes_read=connection.downloaded))
            print("DIRECT_CLEAN_XML",task,e["episode"],{k:{t:sum(r["offsets"][t]["matched"] for r in m["rows"])
                     for t in ("0","1")} for k,m in models.items()},flush=True)
        used=connection.downloaded
    assert len(results)==4
    write(out/"completed.json",dict(utc=now(),plan=p["identity_sha256"],task=task,
               completed_demos=4,actual_raw_bytes=used,new_training=0,new_scored_rollouts=0,rows=results))


if __name__=="__main__":
    q=ArgumentParser(description=__doc__)
    q.add_argument("--freeze",action="store_true")
    q.add_argument("--task",type=int,choices=mine.TASKS)
    args=q.parse_args()
    freeze() if args.freeze else run(args.task)
