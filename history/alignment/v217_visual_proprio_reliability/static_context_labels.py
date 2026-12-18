"""Identify verified clean visual tokens covering static room surfaces."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v164_clean_object_registration import probe
from v201_clean_foreground_support import masks


BASE = Path(__file__).resolve().parent / "static_context"
PLAN = BASE / "plan.json"
WALLS = {"wall_left_visual", "wall_right_visual", "wall_front_visual", "wall_rear_visual",
         "wall_leftcorner_visual", "wall_rightcorner_visual"}
TABLES = {"table", "coffee_table"}
SURFACES = ("room", "work_surface")


def fixed_body(model, body):
    while body:
        if model.body_jntnum[body]:
            return False
        body = model.body_parentid[body]
    return True


def ids(model):
    groups = defaultdict(list)
    for g in range(model.ngeom):
        body = model.geom_bodyid[g]
        name = model.geom_id2name(g)
        if not fixed_body(model, body):
            continue
        if name == "floor" or name in WALLS:
            groups["room"].append(g)
        elif (name == "table_visual"
              or (model.body_id2name(body) in TABLES and model.geom_group[g] == 1)):
            groups["work_surface"].append(g)
    assert groups["room"]
    return {surface: groups[surface] for surface in SURFACES}


def grid(seg, surfaces, geom_type):
    # Same two-axis conversion and 224-to-14 grid as the prior real-RGB registration.
    seg = seg[::-1, ::-1]
    is_geom = seg[..., 0] == geom_type
    return np.stack([masks.coverage_grid(is_geom & np.isin(seg[..., 1], surfaces[key])).reshape(-1)
                     for key in SURFACES])


def freeze():
    foreground = masks.checked()
    receipt_path = masks.BASE / "verified.json"
    receipt = masks.read(receipt_path)
    assert receipt["plan"] == foreground["identity_sha256"] and receipt["original_clean_only"]
    accepted = defaultdict(lambda: defaultdict(set))
    for path, fingerprint in receipt["sources"].items():
        assert sha(path) == fingerprint
        for row in masks.read(path)["rows"]:
            accepted[row["episode"]][row["frame"]].add(row["camera"])
    tasks = []
    for task in foreground["tasks"]:
        result = dict(task)
        chosen = []
        for split, maximum in (("train", 2), ("validation", 1)):
            cases = [x for x in task["cases"]
                     if x["replay"]["split"] == split and accepted[x["replay"]["episode"]]]
            cases.sort(key=lambda x: digest(["static-context-v1", x["replay"]["episode"]]))
            for source in cases[:maximum]:
                episode = source["replay"]["episode"]
                frames = sorted(accepted[episode])
                targets = sorted({frames[0], frames[len(frames) // 2], frames[-1]})
                assert set(targets) <= set(source["frames"])
                chosen.append(dict(source, frames={str(t): sorted(accepted[episode][t]) for t in targets}))
        result["cases"] = chosen
        tasks.append(result)
    paths = (Path(__file__), BASE / "LABEL_GPU.sbatch", masks.PLAN, receipt_path, Path(probe.__file__))
    result = dict(tasks=tasks, sources={str(path): sha(path) for path in paths}, ground_truth_only=True,
                  original_clean_only=True, writable_team_data_bytes=0, policy_updates=0,
                  new_policy_rollouts=0, output_surfaces=list(SURFACES), utc=now())
    result["identity_sha256"] = digest(result)
    assert not PLAN.exists()
    write(PLAN, result)
    print(PLAN, [(x["task"], len(x["cases"])) for x in tasks], flush=True)


def collect(env, renderer, case, task, geom_type):
    original_render = renderer.render
    camera_count = {camera: 0 for camera in probe.CAMERAS.values()}
    camera_view = {camera: view for view, camera in probe.CAMERAS.items()}
    capture = {}

    def render(sim, *args, **kwargs):
        image = original_render(sim, *args, **kwargs)
        camera = kwargs.get("camera_name")
        if kwargs.get("segmentation") and camera in camera_count:
            frame = 8 * camera_count[camera]
            camera_count[camera] += 1
            view = camera_view[camera]
            if view in case["frames"].get(str(frame), ()):
                capture[frame, view] = grid(image, ids(sim.model), geom_type)
        return image

    with patch.object(renderer, "render", render):
        replay = probe.replay(env, case["replay"], task)
    assert all(n == len(replay["rows"]) for n in camera_count.values())
    wanted = {(int(frame), view) for frame, cameras in case["frames"].items() for view in cameras}
    assert set(capture) == wanted
    assert sha(case["registration"]) == case["registration_sha256"]
    old = {r["frame"]: r for r in masks.read(case["registration"])["rows"]}
    new = {r["frame"]: r for r in replay["rows"]}
    results, data, rejected = [], [], []
    for frame, view in sorted(wanted):
        row = dict(task=task["task"], episode=replay["episode"], split=replay["split"], frame=frame, view=view)
        if not any(masks.admitted_view(old[frame], new[frame], obj, view) for obj in old[frame]["views"]):
            rejected.append(row)
            continue
        results.append(row)
        data.append(capture[frame, view])
    return results, data, rejected


def replay():
    assert os.environ.get("SLURM_JOB_ID") and os.environ.get("CUDA_VISIBLE_DEVICES")
    p = masks.read(PLAN)
    assert p["identity_sha256"] == digest({key: value for key, value in p.items() if key != "identity_sha256"})
    assert p["original_clean_only"] and p["policy_updates"] == p["writable_team_data_bytes"] == 0
    assert all(sha(path) == value for path, value in p["sources"].items())
    job = os.environ["SLURM_JOB_ID"]
    shard = int(os.environ["SLURM_ARRAY_TASK_ID"])
    out = BASE / f"GPU_{job}_s{shard}"
    out.mkdir()
    vendor = ROOT / "phase1/vendor/LIBERO"
    os.environ["LIBERO_CONFIG_PATH"] = str(ROOT / "phase1/configs/libero")
    sys.path.insert(0, str(vendor))
    from bind_egl_cuda import bind_egl_to_current_cuda
    from simulator_logging import prepare_simulator_logging
    prepare_simulator_logging(out)
    device = bind_egl_to_current_cuda(out / "binding")
    assert "L40S" in device["CUDA_name"] or "H100" in device["CUDA_name"]
    from libero.libero.envs import OffScreenRenderEnv
    from mujoco import mjtObj
    from robosuite.utils.binding_utils import MjSim

    probe.cv2.setNumThreads(1)
    rows, grids, rejected = [], [], []
    for task in p["tasks"][shard::2]:
        env = OffScreenRenderEnv(
            bddl_file_name=str(vendor / "libero/libero/bddl_files/libero_10" / f"{task['bddl']}.bddl"),
            camera_heights=256, camera_widths=256)
        env.seed(task["settings"]["seed"])
        try:
            for case in task["cases"]:
                try:
                    accepted, features, disagreements = collect(env, MjSim, case, task, int(mjtObj.mjOBJ_GEOM))
                except AssertionError as error:
                    # Preserve exactly the known v164 expert-termination error.
                    if error.__traceback__.tb_next is None:
                        raise
                    import traceback

                    frame = traceback.extract_tb(error.__traceback__)[-1]
                    if frame.name != "replay" or frame.line != "assert len(rows)==len(selected) and env.check_success() and done":
                        raise
                    rejected.append(dict(task=task["task"], episode=case["replay"]["episode"],
                                         reason="expert replay did not meet the original endpoint assertion"))
                    continue
                rows.extend(accepted)
                grids.extend(features)
                rejected.extend(disagreements)
                print("STATIC_CONTEXT", task["task"], case["replay"]["episode"], len(accepted), len(disagreements), flush=True)
        finally:
            env.close()
    dest = out / "labels.npz"
    np.savez_compressed(dest, grid=np.asarray(grids, dtype=np.uint16).reshape(-1, 2, 196))
    write(out / "completed.json", dict(job=job, shard=shard, plan=p["identity_sha256"], rows=rows,
                                    rejected=rejected, grid=str(dest), grid_sha256=sha(dest),
                                    synthetic_rgb_saved=0, new_rollouts=0, policy_updates=0, shared_writes=0))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    freeze() if parser.parse_args().freeze else replay()
