"""Measure conservative fingertip-to-target distances in exact archived physics replays."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

from v33.common import ROOT, digest, now, sha, write
from v33.evaluate import array_hash
from v149_background_contact_replay.replay import Trace
from v227_clean_metric_geometry.depth import read


BASE = Path(__file__).resolve().parent
ALIGNMENT = ROOT / "alignment"
ARCHIVE = ALIGNMENT / "v208_query_free_background_mechanics"
PHYSICS = ALIGNMENT / "reports/shared_failure_grasp_stages_6arms_20261121.json"
CEILING = ALIGNMENT / "reports/native784_control_ceiling_20261121.json"
VENDOR = ROOT / "phase1/vendor/LIBERO"
PLAN = BASE / "plan.json"
CUTOFFS = (.02, .04)


def bounds(kind, size, points, mesh):
    """Distance to the collision volume, or mesh AABB/vertex bounds."""
    x = np.abs(points)
    if kind == "MESH":
        low, high, tree = mesh
        dx = np.maximum(np.maximum(low-points, points-high), 0)
        return np.linalg.norm(dx,axis=1), tree.query(points)[0]
    if kind == "BOX":
        distance = np.linalg.norm(np.maximum(x-size,0),axis=1)
    elif kind == "SPHERE":
        distance = np.maximum(np.linalg.norm(points,axis=1)-size[0],0)
    elif kind == "CAPSULE":
        endpoint = np.clip(points[:,2], -size[1], size[1])
        shifted = points - np.stack((endpoint*0,endpoint*0,endpoint),axis=1)
        distance = np.maximum(np.linalg.norm(shifted,axis=1)-size[0],0)
    elif kind == "CYLINDER":
        radial = np.maximum(np.linalg.norm(points[:,:2],axis=1)-size[0],0)
        height = np.maximum(x[:,2]-size[1],0)
        distance = np.hypot(radial,height)
    else:
        raise ValueError(f"Unverified target collision geometry {kind}")
    return distance,distance


def check_bounds():
    p = np.array([[0.,0.,0.],[2.,0.,0.]])
    for kind in ("BOX","SPHERE","CAPSULE","CYLINDER"):
        a,b = bounds(kind,np.ones(3),p,None)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(a,[0.,1.])
    vertex = np.array([[-1.,-1.,-1.],[1.,1.,1.]])
    l,u = bounds("MESH",None,p,(vertex.min(0),vertex.max(0),cKDTree(vertex)))
    assert l[0] == 0 and l[1] == 1 and (u > l).all()


class Target:
    def __init__(self, env, trace, name):
        from mujoco import mjtGeom

        model = env.sim.model
        robot = env.robots[0].gripper.important_geoms
        sides = [robot[f"{side}_fingerpad"] for side in ("left","right")]
        assert all(len(side) == 1 for side in sides), sides
        self.pads = [model.geom_name2id(side[0]) for side in sides]
        self.geometries = []
        for idx in sorted(trace.targets[trace.names.index(name)]):
            kind = mjtGeom(int(model.geom_type[idx])).name.removeprefix("mjGEOM_")
            mesh = None
            if kind == "MESH":
                key = int(model.geom_dataid[idx])
                assert key >= 0
                start, count = int(model.mesh_vertadr[key]), int(model.mesh_vertnum[key])
                vertices = model.mesh_vert[start:start+count].astype(float)
                assert count >= 4 and vertices.shape == (count,3)
                mesh = vertices.min(0),vertices.max(0),cKDTree(vertices)
            self.geometries.append((idx, kind, model.geom_size[idx].copy(), mesh))
        assert self.geometries

    def distance(self, data):
        pads = data.geom_xpos[self.pads]
        lower, upper = [], []
        for idx, kind, size, mesh in self.geometries:
            local = (pads-data.geom_xpos[idx]) @ data.geom_xmat[idx].reshape(3,3)
            a,b = bounds(kind,size,local,mesh)
            lower.append(a)
            upper.append(b)
        l,u = np.min(lower,axis=0),np.min(upper,axis=0)
        assert np.isfinite([l,u]).all() and (l <= u+1e-10).all()
        # Store both the closest single pad and the worst of the two pads at the same time.
        return [float(l.min()), float(u.min()), float(l.max()), float(u.max())]


def freeze():
    assert not PLAN.exists()
    check_bounds()
    physical = read(PHYSICS)
    persistent = read(CEILING)
    hard = set(persistent["metrics"]["Background Textures"]["failed_by_every_setting"])
    ref = {}
    for row in physical["rows"]:
        target = row["query_free"]["clean"]["reference"]
        assert target and target == row["query_free"]["background"]["reference"]
        assert ref.setdefault(row["clean_case"],target) == target
        ref[row["case"]] = target
    files = (Path(__file__), BASE/"MEASURE_CPU.sbatch", BASE/"VERIFY_CPU.sbatch", PHYSICS, CEILING)
    sources = {str(p):sha(p) for p in files}
    chosen = {}
    for part in range(2):
        section = ARCHIVE/f"part{part}"
        plan_file, verifier = (section/name for name in ("plan.json","verified.json"))
        assert physical["source_sha256"][str(verifier)] == sha(verifier)
        plan, proof = map(read,(plan_file,verifier))
        completed = section/f"GPU_{proof['job']}"/"completed.json"
        assert sha(completed) == proof["receipt_sha256"]
        entries = read(completed)["hashes"]
        sources.update({str(p):sha(p) for p in (plan_file,verifier,completed)})
        for case, own in plan["records"]["query_free"].items():
            folder = completed.parent/"query_free"/case
            old_result = folder/"completed.json"
            assert sha(old_result) == entries[f"query_free/{case}"]
            old = read(old_result)
            assert old["exact_start"] and old["exact_termination"]
            assert old["exact_action_sha256"] == own["actions_sha256"]
            original_folder = Path(own["metadata"]).parent
            start_file = original_folder/"initial_sim_state.npy"
            raw_file = original_folder/"raw_initial_state_guard.json"
            raw = read(raw_file)
            origin, canonical = (Path(own["case"]["canonical_start_reference"]), read(own["case"]["canonical_start_reference"]))
            assert own["case"]["canonical_reference_sha256"] == sha(origin)
            assert array_hash(np.load(start_file,allow_pickle=False)) == canonical["post_warmup_simulator_state_sha256"]
            assert own["case"]["spec"]["init_state_id"] == raw["requested_init_state_id"] and raw["passed"]
            trace_file = folder/"contact_trace.json"
            assert old["hash_sources"][trace_file.name] == sha(trace_file)
            task = own["case"]["spec"]["base_task_name"]
            init = VENDOR/"libero/libero/init_files/libero_10"/f"{task}.pruned_init"
            bddl = VENDOR/"libero/libero/bddl_files/libero_10"/f"{task}.bddl"
            for p in (start_file,raw_file,trace_file,bddl,init):
                sources[str(p)] = sha(p)
            assert case not in chosen
            chosen[case] = dict(own, target=ref[case], trace=str(trace_file), initial=str(start_file),
                                raw=raw["canonical_float64_sha256"], init=str(init), bddl=str(bddl),
                                persistent_background_failure=case in hard)
    assert len(chosen) == 60 and len(hard) == 24 and set(chosen) == set(ref)
    p = dict(utc=now(), only_existing_actions=True, no_rgb=True, no_policy=True,
             cases=chosen, distance_thresholds_m=CUTOFFS, sources=sources)
    p["identity_sha256"] = digest(p)
    write(PLAN,p)
    print("60 exact archive commands locked", p["identity_sha256"], flush=True)


def simulate(rec, env):
    import torch
    from robosuite.utils.transform_utils import quat2axisangle

    spec = rec["case"]["spec"]
    assert spec["policy_seed"] == 7
    assert sha(rec["actions"]) == rec["actions_sha256"]
    actions = np.load(rec["actions"],allow_pickle=False)
    assert actions.shape == (rec["steps"],7)
    raw = torch.load(Path(rec["init"]),map_location="cpu",weights_only=False)[spec["init_state_id"]]
    assert array_hash(np.asarray(raw,dtype=np.float64)) == rec["raw"]
    env.seed(7)
    env.reset()
    env.set_init_state(raw)
    for _ in range(10):
        obs,_,_,_=env.step([0,0,0,0,0,0,-1])
    actual = env.sim.get_state().flatten()
    expected = np.load(rec["initial"],allow_pickle=False)
    np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-10)
    state = np.r_[obs["robot0_eef_pos"],quat2axisangle(obs["robot0_eef_quat"].copy()),obs["robot0_gripper_qpos"]].astype(np.float32)
    assert array_hash(state) == read(rec["case"]["canonical_start_reference"])["proprio_sha256"]
    report = read(rec["trace"])
    trace = Trace(env)
    assert trace.names == report["subjects"] and trace.goals == report["goals"] and trace.movable == report["movable"]
    target = Target(env,trace,rec["target"])
    idx = trace.names.index(rec["target"])
    distances = []
    largest_position_delta = 0.

    def sample(step, grip):
        nonlocal largest_position_delta
        trace.record(env,grip)
        a,b = trace.samples[-1],report["samples"][step]
        assert a[:2] == b[:2] and a[-1] == b[-1], (step,a,b)
        delta = float(np.max(np.abs(np.asarray(a[2])-np.asarray(b[2]))))
        assert delta < 1e-8, (step,delta)
        largest_position_delta = max(delta,largest_position_delta)
        distances.append(target.distance(env.sim.data))

    sample(0,None)
    for index,command in enumerate(actions,1):
        _,_,done,_ = env.step(command.tolist())
        sample(index,bool(command[6]>0))
        if done:
            assert index == len(actions)
    assert env.check_success() == rec["success"]
    old_contact = next((i for i,s in enumerate(report["samples"]) if s[1][idx]),None)
    intervals = np.asarray(distances)
    assert len(intervals) == len(report["samples"])
    return dict(start_state_max_abs=float(np.max(np.abs(actual-expected))),
                positions_max_abs_m=largest_position_delta, old_contact_step=old_contact,
                samples=len(intervals), any_pad_min_interval_m=intervals[:,:2].min(0).tolist(),
                both_pads_min_interval_m=intervals[:,2:].min(0).tolist(),
                min_before_first_contact_m=intervals[:max(1,old_contact or len(intervals))].min(0).tolist())


def run(task, pilot=False):
    from simulator_logging import prepare_simulator_logging

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and "SLURM_JOB_ID" in os.environ
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k != "identity_sha256"})
    assert all(sha(path)==h for path,h in p["sources"].items())
    selected = {name:rec for name,rec in p["cases"].items() if rec["case"]["task_index"] == task}
    assert len(selected) == 6
    if pilot:
        candidates = list(selected)
        clean = next(name for name in candidates if name.startswith("clean"))
        bg = next(name for name in candidates if name.startswith("plus"))
        selected = {name:selected[name] for name in (clean,bg)}
    out = BASE/f"CPU_{os.environ['SLURM_JOB_ID']}_t{task:02d}"
    out.mkdir(exist_ok=False)
    os.environ["LIBERO_CONFIG_PATH"] = str(ROOT/"phase1/configs/libero")
    sys.path.insert(0,str(VENDOR))
    prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv

    bddl, = {rec["bddl"] for rec in selected.values()}
    results = {}
    for name,rec in selected.items():
        env = ControlEnv(bddl,has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
        try:
            results[name] = simulate(rec,env)
        finally:
            env.close()
        print("ARCHIVED_TARGET_DISTANCE",name,results[name],flush=True)
    write(out/"completed.json",dict(plan=p["identity_sha256"],task=task,pilot=pilot,rows=results,
          policy_inference=False,scored_rollouts=0,shared_writes=0))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",action="store_true")
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--task",type=int,choices=range(10))
    args = parser.parse_args()
    freeze() if args.freeze else run(args.task,args.pilot)
