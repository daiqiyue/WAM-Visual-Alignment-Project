"""Check higher-density local normals without saving images or changing policy."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v201_clean_foreground_support import masks
from v227_clean_metric_geometry.depth import read
from v237_grip_relative_surface import prepare as parent
from v242_grip_surface_orientation.screen import BASE, principal_plane


PLAN = BASE / "ray_plan.json"
TASKS = (0, 2, 4, 9)
PIXEL_OFFSETS = np.array([(x, y, 0.) for y in (0, -5, 5) for x in (0, -5, 5)], dtype=float)
# Keep only the trials with physically consistent fine and coarse depths.
DEPTH_AGREEMENT = .004


def ray_target(data, model, origin, camera_rotation, rays, groups, object_geoms):
    from mujoco import mj_ray

    directions = rays @ camera_rotation.T
    lengths = np.linalg.norm(directions, axis=1)
    hits = np.full(len(rays), -1, dtype=np.int32)
    depths = np.empty(len(rays))
    for i, (direction, length) in enumerate(zip(directions, lengths, strict=True)):
        slot = hits[i:i+1]
        travel = mj_ray(model, data, origin, direction / length, groups, 1, -1, slot)
        depths[i] = travel / length
    if hits[0] not in object_geoms or not np.all(hits == hits[0]) or (depths <= 0).any():
        return None, "not_single_visible_object_geometry"
    points = rays * depths[:, None]
    mean, span, normal = principal_plane(points)
    if span[1] < .0015 or span[2] > .0007:
        return None, "local_plane_unstable"
    if normal @ -mean < 0:
        normal = -normal
    if normal @ -mean < .25 * np.linalg.norm(mean):
        return None, "grazing_view"
    return (normal, float(depths[0])), None


def test_physical_ray():
    from mujoco import MjData, MjModel, mj_forward

    model = MjModel.from_xml_string('<mujoco><worldbody><geom name="plane" type="plane" pos="0 0 -0.25" size="1 1 0.01"/></worldbody></mujoco>')
    data = MjData(model)
    mj_forward(model, data)
    rays = np.array([0., 0., -1.]) + PIXEL_OFFSETS / 180.
    origin = np.zeros(3)
    groups = np.ones(6, dtype=np.uint8)
    result, reason = ray_target(data, model, origin, np.eye(3), rays, groups, {0})
    assert reason is None
    np.testing.assert_allclose(result[0], [0, 0, 1], atol=1e-14)
    np.testing.assert_allclose(result[1], .25, atol=1e-14)
    assert ray_target(data, model, origin, np.eye(3), rays, groups, {1})[0] is None


def freeze():
    assert not PLAN.exists()
    test_physical_ray()
    actor_plan = read(parent.PLAN)
    selected = defaultdict(dict)
    for split, rows in actor_plan["rows"].items():
        samples = defaultdict(list)
        for sample in rows:
            w = sample["window"]
            if w["task_index"] in TASKS:
                samples[w["task_index"], w["episode_index"]].append(sample)
        for task in TASKS:
            options = sorted((key for key in samples if key[0] == task),
                             key=lambda key: digest([242, split, key[1]]))
            assert len(options) >= 2
            for key in options[:2]:
                selected[str(task)][str(key[1])] = samples[key]
    selected = dict(selected)
    assert len({ep for group in selected.values() for ep in group}) == 16
    files = (Path(__file__), BASE / "RAY_CPU.sbatch", parent.PLAN, masks.PLAN,
             parent.camera.CALIBRATION, masks.BASE/"verified.json", BASE/"verified.json")
    plan = dict(utc=now(), only_original_clean=True, tasks=list(TASKS), selected=selected,
                depth_agreement_m=DEPTH_AGREEMENT, ray_offsets=PIXEL_OFFSETS.tolist(),
                sources={str(path): sha(path) for path in files})
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)
    print("frozen sixteen original demonstrations", plan["identity_sha256"], flush=True)


def object_labels(selected, episodes, distances, rigs):
    wanted = {(int(ep), sample["window"]["frame"], p["tile"]): p["target"]
              for ep, samples in selected.items() for sample in samples for p in sample["tiles"]}
    frames = {(ep, frame) for ep, frame, _ in wanted}
    targets = defaultdict(dict)
    proof = read(masks.BASE / "verified.json")
    for path, checksum in proof["sources"].items():
        assert sha(path) == checksum
        label = read(path)
        assert sha(label["coverage"]) == label["coverage_sha256"]
        with np.load(label["coverage"], allow_pickle=False) as archive:
            grids = archive["coverage"]
        for row, grid in zip(label["rows"], grids, strict=True):
            ep, frame = row["episode"], row["frame"]
            if row["camera"] != parent.WRIST or (ep, frame) not in frames:
                continue
            split, task, quantiles, flags = distances[ep, frame]
            assert split == episodes[ep]["split"] == row["split"] and task == episodes[ep]["task_index"]
            rig = rigs[episodes[ep]["instruction"]]["geometry"]["wrist"]
            points, _, tiles = parent.surface(grid.astype(float) / 65535, quantiles, flags, rig)
            for tile in tiles:
                key = ep, frame, int(tile)
                if key not in wanted:
                    continue
                np.testing.assert_allclose(wanted[key], points[tile], rtol=0, atol=1e-9)
                assert key not in targets[ep]
                targets[ep][key] = (row["object"], float(quantiles[tile, 1]))
    assert sum(map(len, targets.values())) == len(wanted)
    return targets


def replay(task):
    from mujoco import MjvOption
    from simulator_logging import prepare_simulator_logging
    from v164_clean_object_registration.probe import segmentation_geoms
    from v212_clean_bilateral_grasp_targets import labels

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and "SLURM_JOB_ID" in os.environ
    plan = read(PLAN)
    assert plan["identity_sha256"] == digest({k: v for k,v in plan.items() if k != "identity_sha256"})
    assert all(sha(p) == h for p,h in plan["sources"].items())
    selected = plan["selected"][str(task)]
    spec = masks.checked()["tasks"][task]
    episodes = {e["episode_index"]: e for e in read(parent.camera.DATASET)["episodes"]}
    calibration = read(parent.camera.CALIBRATION)
    assert not calibration["used_Plus"]
    rigs = calibration["camera_calibration"]
    distances, _ = parent.verified_depth()
    tiles = object_labels(selected, episodes, distances, rigs)
    vendor = ROOT / "phase1/vendor/LIBERO"
    os.environ["LIBERO_CONFIG_PATH"] = str(ROOT / "phase1/configs/libero")
    sys.path.insert(0, str(vendor))
    output = BASE / f"RAY_{os.environ['SLURM_JOB_ID']}_t{task:02d}"
    output.mkdir(exist_ok=False)
    prepare_simulator_logging(output)
    from libero.libero.envs.env_wrapper import ControlEnv

    bddl = vendor / "libero/libero/bddl_files/libero_10" / f"{spec['bddl']}.bddl"
    env = ControlEnv(str(bddl), has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    env.seed(spec["settings"]["seed"])
    groups = MjvOption().geomgroup.astype(np.uint8, copy=True)
    groups[0], groups[1] = 0, 1
    rows = []
    old_points = labels.side_points
    try:
        for member in spec["cases"]:
            case = member["replay"]
            ep = case["episode"]
            if str(ep) not in selected:
                continue
            frame, geometries = 0, None
            results = []
            local = defaultdict(list)
            for (_, index, tile), (name, depth) in tiles[ep].items():
                local[index].append((tile, name, depth))
            rig = rigs[episodes[ep]["instruction"]]["geometry"]["wrist"]
            rig_rotation = np.asarray(rig["hand_to_camera_rotation"])
            tile_rays = parent.camera.rays(rig["fovy"])
            offsets = PIXEL_OFFSETS / (128. / np.tan(np.deg2rad(rig["fovy"] / 2)))

            def capture(env, trace):
                nonlocal frame, geometries
                if frame in local:
                    if geometries is None:
                        geometries = {k: set(v) for k,v in segmentation_geoms(env, trace).items()}
                    sim = env.sim
                    camera = sim.model.camera_name2id("robot0_eye_in_hand")
                    origin = sim.data.cam_xpos[camera]
                    rotation = sim.data.cam_xmat[camera].reshape(3, 3)
                    for tile, name, coarse in local[frame]:
                        rays = tile_rays[tile] + offsets
                        value, reason = ray_target(sim.data._data, sim.model._model, origin, rotation, rays, groups, geometries[name])
                        result = dict(frame=frame, tile=int(tile), object=name, rejection=reason)
                        if value is not None:
                            normal, center = value
                            diff = abs(center - coarse)
                            result["camera_z_error_m"] = diff
                            if diff <= DEPTH_AGREEMENT:
                                result["tool_normal"] = (normal @ rig_rotation.T).tolist()
                            else:
                                result["rejection"] = "coarse_center_depth_disagrees"
                        results.append(result)
                frame += 1
                return old_points(env, trace)

            with patch.object(labels, "side_points", capture):
                trace = labels.original_run(env, case, spec["settings"], spec["admission"])
            assert len(results) == len(tiles[ep])
            for row in results:
                if not trace["completed"] or not trace["pose"][row["frame"]]:
                    row.pop("tool_normal", None)
                    row["rejection"] = "original_replay_pose_or_endpoint"
                row.update(episode=ep, split=case["split"], task=task)
            rows.extend(results)
            print("RAY_CLEAN", task, ep, len(results), sum("tool_normal" in r for r in results), flush=True)
    finally:
        env.close()
    result = Counter(row["rejection"] or "accepted" for row in rows)
    write(output/"completed.json", dict(plan=plan["identity_sha256"], task=task, rows=rows,
          count=dict(result), original_clean_only=True, scored_rollouts=0, policy_updates=0))
    print(result, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--freeze", action="store_true")
    cli.add_argument("--task", type=int, choices=TASKS)
    args = cli.parse_args()
    freeze() if args.freeze else replay(args.task)
