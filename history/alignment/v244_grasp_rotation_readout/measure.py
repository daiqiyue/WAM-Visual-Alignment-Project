"""Read the relative rotation toward a successful physical grasp from clean features."""

from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from v33.common import ROOT, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v201_clean_foreground_support import masks
from v213_bilateral_contact_readout import probe
from v227_clean_metric_geometry.depth import read
from v227_clean_metric_geometry.recovery.depth_readout import coefficient


BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"
PARTS = ("train","validation")
METHODS = ("hold_current","current_proprio_task","proprio_mask","proprio_mask_visual","proprio_mask_shifted")


def relative(current, future):
    return (Rotation.from_rotvec(current).inv() * Rotation.from_rotvec(future)).as_rotvec()


def angle(predicted, observed):
    return np.rad2deg((Rotation.from_rotvec(predicted).inv()*Rotation.from_rotvec(observed)).magnitude())


def freeze():
    assert not PLAN.exists()
    step = np.deg2rad([0.,17.,0.])
    np.testing.assert_allclose(relative(np.zeros(3),step),step,atol=1e-14)
    anchor = Rotation.from_euler("xyz",[23,41,-12],degrees=True)
    np.testing.assert_allclose(relative(anchor.as_rotvec(),(anchor*Rotation.from_rotvec(step)).as_rotvec()),step,atol=1e-14)
    np.testing.assert_allclose(angle(np.zeros((1,3)),step[None]),[17.],atol=1e-13)
    feature = probe.checked()
    gpu = probe.BASE/"GPU_7210394/completed.json"
    slurm_done("7210394")
    result = read(gpu)
    assert result["plan"] == feature["identity_sha256"] and result["unchanged_native_model"]
    assert result["original_clean_only"] and result["policy_updates"] == result["new_rollouts"] == 0
    paths = [Path(__file__), BASE/"MEASURE_CPU.sbatch", probe.PLAN, gpu, masks.PLAN]
    for split in PARTS:
        cache = result["assets"][split]
        paths.append(Path(cache["path"]))
        assert sha(cache["path"]) == cache["sha256"] and cache["rows"] == digest(feature["records"][split])
    cases = {x["replay"]["episode"]:x["replay"] for task in masks.checked()["tasks"] for x in task["cases"]}
    sources = {str(path):sha(path) for path in paths}
    for split in PARTS:
        for row in feature["records"][split]:
            case = cases[row["episode"]]
            path = ROOT/case["original_parquet"]
            assert case["split"] == row["split"] == split and row["transport_metres"] >= .02
            assert row["event"] > row["frame"] and 2 <= row["event"]-row["frame"] <= 16
            key = str(path)
            if key not in sources:
                assert sha(path) == case["parquet_sha256"]
                sources[key] = case["parquet_sha256"]
    p = dict(utc=now(), only_original_clean=True, source_feature_job=result["job"], feature_plan=feature["identity_sha256"],
             target="current tool rotation inverse times tool rotation at verified future bilateral contact",
             successful_grasp="two fingers on same object and later object motion >= 2 cm",
             minimum_rotation_report_degrees=5, fit_methods=METHODS, sources=sources)
    p["identity_sha256"] = digest(p)
    write(PLAN,p)
    print("frozen clean actual grasp rotation",p["identity_sha256"],flush=True)


def data(part, plan, roots, files):
    import pyarrow.parquet as pq

    rows, states = plan["records"][part], {}
    features_file = files["assets"][part]["path"]
    with np.load(features_file,allow_pickle=False) as archive:
        x = {k:archive[k] for k in ("geometry","visual","shifted")}
    target = []
    for index,row in enumerate(rows):
        ep = row["episode"]
        if ep not in states:
            path = ROOT/roots[ep]["original_parquet"]
            states[ep] = np.asarray(pq.read_table(path,columns=["observation.state"]).column(0).to_pylist())
        state = states[ep]
        current, future = state[[row["frame"],row["event"]],:]
        # Archived geometry contains the same raw current proprio in slots 7:15.
        np.testing.assert_allclose(current,x["geometry"][index,7:15],rtol=0,atol=1e-7)
        target.append(relative(current[3:6],future[3:6]))
    return x,np.asarray(target),np.asarray([row["episode"] for row in rows])


def matrices(x):
    a = x["geometry"]
    return dict(current_proprio_task=a[:,7:],proprio_mask=a,
                proprio_mask_visual=np.c_[a,x["visual"]],proprio_mask_shifted=np.c_[a,x["shifted"]])


def report(errors, group, keep):
    episodes = np.unique(group[keep])
    if len(episodes) == 0:
        return dict(events=0,episodes=0)
    means = {k:np.array([v[keep & (group==ep)].mean() for ep in episodes]) for k,v in errors.items()}
    rng = np.random.default_rng(244)
    draws = rng.integers(0,len(episodes),(10000,len(episodes)))
    result = {}
    for ref in METHODS:
        if ref == "proprio_mask_visual":
            continue
        diff = means["proprio_mask_visual"]-means[ref]
        result[ref] = dict(delta_degrees=float(diff.mean()),
                            episode_95_degrees=np.quantile(diff[draws].mean(1),[.025,.975]).tolist())
    return dict(events=int(keep.sum()),episodes=len(episodes),
                angular_error_degrees={k:float(v.mean()) for k,v in means.items()},visual_vs=result)


def run():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k != "identity_sha256"})
    assert p["only_original_clean"] and all(sha(path) == h for path,h in p["sources"].items())
    feature = probe.checked()
    directory = probe.BASE/f"GPU_{p['source_feature_job']}"
    cache = read(directory/"completed.json")
    roots = {x["replay"]["episode"]:x["replay"] for task in masks.checked()["tasks"] for x in task["cases"]}
    train,y,episodes = data("train",feature,roots,cache)
    held,actual,validation = data("validation",feature,roots,cache)
    assert not set(episodes) & set(validation)
    counts = Counter(episodes)
    mass = np.array([1/counts[ep] for ep in episodes])
    weights = {k:np.stack([coefficient(matrix,component,mass) for component in y.T],axis=1)
               for k,matrix in matrices(train).items()}
    errors = {k:angle(x@weights[k],actual) for k,x in matrices(held).items()}
    errors["hold_current"] = angle(np.zeros_like(actual),actual)
    threshold = p["minimum_rotation_report_degrees"]
    result = dict(complete=report(errors,validation,np.ones(len(validation),dtype=bool)),
                  at_least_five_degrees=report(errors,validation,errors["hold_current"]>=threshold))
    path = BASE/"verified.json"
    assert not path.exists()
    write(path,dict(utc=now(),status="completed",original_clean_only=True,plan=p["identity_sha256"],
         distinct_episodes=dict(train=len(counts),validation=len(set(validation))), results=result,
         validation_error_degrees={k:v.tolist() for k,v in errors.items()},
         policy_updates=0, new_rollouts=0, shared_writes=0))
    print(result,flush=True)


if __name__ == "__main__":
    import sys
    freeze() if sys.argv[1:] == ["--freeze"] else run()
