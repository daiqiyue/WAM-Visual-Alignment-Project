"""Validate and collect camera-Z only in the robot's near workspace."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v227_clean_metric_geometry import depth
from v227_clean_metric_geometry.recovery.depth_recovery import stable_labels


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
MAX_CAMERA_Z_METRES = 1.5
MAX_RAY_ERROR_METRES = .003


def same_surface_ray_check(sim, camera, seg, z, eligible):
    from mujoco import mj_ray

    model, data = sim.model, sim.data
    cam = model.camera_name2id(camera)
    rotation = data.cam_xmat[cam].reshape(3, 3)
    origin = data.cam_xpos[cam]
    groups = sim._render_context_offscreen.vopt.geomgroup.astype(np.uint8, copy=True)
    focal = .5 * depth.RAYS / np.tan(np.deg2rad(.5 * model.cam_fovy[cam]))
    y, x = np.where(eligible & stable_labels(seg))
    attempt = min(96, len(x))
    if attempt < 48:
        return None
    choice = np.linspace(0, len(x)-1, attempt, dtype=np.int64)
    y, x = y[choice], x[choice]
    center = depth.RAYS * .5
    rays = np.stack(((x+.5-center)/focal, (y+.5-center)/focal, -np.ones(attempt)), axis=1)
    directions = rays @ rotation.T
    lengths = np.linalg.norm(directions, axis=1)
    hit = np.zeros(1, dtype=np.int32)
    errors = []
    for j, direction in enumerate(directions / lengths[:, None]):
        distance = mj_ray(model._model, data._data, origin, direction, groups, 1, -1, hit)
        if distance > 0 and hit[0] == int(seg[y[j],x[j],1]):
            errors.append(abs(float(z[y[j], x[j]]) - distance / lengths[j]))
    matched = len(errors)
    assert matched >= .5 * attempt, (camera, "ray_geometry_identity", matched, attempt)
    estimate = float(np.quantile(errors, .95))
    assert np.isfinite(estimate) and estimate < MAX_RAY_ERROR_METRES, (camera, "near_geometry_ray_depth", matched, estimate)
    return dict(hits=matched, attempted=attempt, p95_metres=estimate)


def capture_case(env, case, task):
    from mujoco import mjtObj
    from robosuite.utils.binding_utils import MjSim
    from robosuite.utils.camera_utils import get_real_depth_map
    from v164_clean_object_registration import probe
    from v201_clean_foreground_support import masks

    counter = Counter()
    captured = {}
    original = MjSim.render
    geom_type = int(mjtObj.mjOBJ_GEOM)

    def render(sim, *args, **kwargs):
        camera = kwargs.get("camera_name")
        if not kwargs.get("segmentation") or camera not in depth.VIEWS:
            return original(sim, *args, **kwargs)
        frame = probe.STRIDE * counter[camera]
        counter[camera] += 1
        view = depth.VIEWS[camera]
        if view not in case["frames"].get(str(frame), []):
            return original(sim, *args, **kwargs)
        assert not kwargs.get("depth")
        seg, buffer = original(sim, *args, **dict(kwargs, depth=True))
        z = get_real_depth_map(sim, buffer.astype(np.float64))
        assert np.isfinite(z).all() and (z > 0).all()
        walls = [sim.model.geom_name2id(name) for name in sim.model.geom_names
                 if name and name.startswith("wall_")]
        usable = (seg[...,0] == geom_type) & (z <= MAX_CAMERA_Z_METRES) & ~np.isin(seg[...,1], walls)
        physical = same_surface_ray_check(sim, camera, seg, z, usable)
        quantiles, area = depth.metrics(z, usable)
        captured[frame, view] = quantiles, area, physical
        return seg

    with patch.object(MjSim, "render", render):
        result = probe.replay(env, case["replay"], task)
    assert all(counter[c] == len(result["rows"]) for c in depth.VIEWS)
    assert captured.keys() == {(int(f),v) for f,views in case["frames"].items() for v in views}
    assert sha(case["registration"]) == case["registration_sha256"]
    old = {r["frame"]:r for r in depth.read(case["registration"])["rows"]}
    new = {r["frame"]:r for r in result["rows"]}
    rows, depths, hits, rejected = [], [], [], []
    for (frame, view), (quantiles, area, physical) in sorted(captured.items()):
        row = dict(episode=result["episode"], split=result["split"], task=task["task"], frame=frame, view=view)
        if not any(masks.admitted_view(old[frame],new[frame],obj,view) for obj in old[frame]["views"]):
            rejected.append(dict(row, reason="strict_original_rgb_and_pose_registration"))
            continue
        rows.append(dict(row, static_world_geometry_check=physical))
        depths.append(quantiles)
        hits.append(area)
    return rows, depths, hits, rejected


def freeze():
    original_path = BASE.parent / "recovery" / "plan.json"
    original = depth.read(original_path)
    assert original["identity_sha256"] == digest({k:v for k,v in original.items() if k != "identity_sha256"})
    assert all(sha(p) == h for p,h in original["source_sha256"].items())
    candidates = (Path(__file__), original_path, BASE/"WORKSPACE_GPU.sbatch", BASE/"WORKSPACE_CPU.sbatch")
    scope = dict(original, utc=now(), parent_failed_plan=original["identity_sha256"],
                 workspace=dict(excludes_background_wall_geoms=True, maximum_camera_z_metres=MAX_CAMERA_Z_METRES),
                 validation_sampling="independent MuJoCo raycast on stable near pixels with identical surface ID",
                 max_p95_metric_error=MAX_RAY_ERROR_METRES)
    scope["source_sha256"] = {**original["source_sha256"], **{str(p):sha(p) for p in candidates}}
    del scope["identity_sha256"]
    scope["identity_sha256"] = digest(scope)
    assert not PLAN.exists()
    write(PLAN, scope)
    print("WORKSPACE_DEPTH_PLAN", scope["identity_sha256"], scope["selected_views"], flush=True)


def main(stage):
    if stage == "freeze":
        freeze()
        return
    depth.BASE, depth.PLAN, depth.capture_case = BASE, PLAN, capture_case
    if stage == "audit":
        depth.audit()
    else:
        depth.replay(pilot=(stage == "pilot"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "pilot", "replay", "audit"))
    main(parser.parse_args().stage)
