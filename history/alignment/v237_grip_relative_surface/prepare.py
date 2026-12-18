"""Lock tool-relative object surface targets from verified original clean wrist observations."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v201_clean_foreground_support import masks
from v227_clean_metric_geometry import depth
from v227_clean_metric_geometry.admitted import admitted_depth
from v230_gravity_height_readout import screen as camera


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
WRIST = "wrist_image"
SPLITS = ("train", "validation")
MIN_OBJECT = .80
MAX_DEPTH_SPREAD_M = .035
MAX_TOOL_DISTANCE_M = .35
MAX_FRAMES = 8
MAX_TILES = 6


def grip_rays(rig):
    rotation = np.asarray(rig["hand_to_camera_rotation"], dtype=float)
    offset = np.asarray(rig["grip_to_camera_in_hand"], dtype=float)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=2e-5)
    assert np.linalg.det(rotation) > .9999 and offset.shape == (3,)
    return offset, camera.rays(rig["fovy"]) @ rotation.T


def surface(grid, quantiles, support, rig):
    assert grid.shape == support.shape == (196,) and quantiles.shape == (196, 3)
    offset, directions = grip_rays(rig)
    xyz = offset + directions * quantiles[:, 1, None]
    valid = ((grid >= MIN_OBJECT) & (support >= MIN_OBJECT) & np.isfinite(quantiles).all(axis=1)
             & (quantiles[:, 1] >= .07) & (quantiles[:, 2] - quantiles[:, 0] <= MAX_DEPTH_SPREAD_M)
             & (np.linalg.norm(xyz, axis=1) <= MAX_TOOL_DISTANCE_M))
    return xyz, directions, np.flatnonzero(valid)


def self_test():
    from scipy.spatial.transform import Rotation

    rig = dict(fovy=75., hand_to_camera_rotation=Rotation.from_euler("y", 30, degrees=True).as_matrix(),
               grip_to_camera_in_hand=[-.005, .012, .025])
    grid = np.zeros(196)
    grid[[0, 1, 2, 3]] = [.90, .10, .95, .95]
    q = np.tile([.22, .225, .23], (196, 1))
    q[2, 2] = .30
    support = np.ones(196)
    support[3] = .5
    points, direction, selected = surface(grid, q, support, rig)
    assert selected.tolist() == [0]
    observed = np.array([.2, -.07, 1., .3, .6, -.2])
    origin, rotation = camera.camera(observed, rig)
    target_from_world = origin + camera.rays(75.)[0] @ rotation.T * q[0, 1]
    expected = observed[:3] + points[0] @ Rotation.from_rotvec(observed[3:6]).as_matrix().T
    np.testing.assert_allclose(target_from_world, expected, atol=1e-10)
    assert np.isfinite(direction).all()


def verified_depth():
    source = admitted_depth.BASE / "verified.json"
    proof, plan = map(depth.read, (source, admitted_depth.PLAN))
    assert proof["only_original_clean"] and proof["plan"] == plan["identity_sha256"]
    assert proof["policy_updates"] == proof["new_scored_rollouts"] == 0
    sources, wrist = {}, {}
    for path, checksum in proof["sources"].items():
        assert sha(path) == checksum
        shard = depth.read(path)
        assert sha(shard["npz"]) == shard["sha256"]
        sources.update({path: checksum, shard["npz"]: shard["sha256"]})
        with np.load(shard["npz"], allow_pickle=False) as data:
            for row, quantiles, flags in zip(shard["rows"], data["depth_quantiles"], data["valid_ray_fraction"], strict=True):
                ep, frame, view = depth.row_key(row)
                if view == WRIST:
                    assert (ep, frame) not in wrist and row["static_world_geometry_check"]["p95_metres"] < .003
                    wrist[ep, frame] = (row["split"], row["task"], quantiles, flags)
    return wrist, sources


def scan(episodes, label_proof, distances, rigs):
    tallies, sources = defaultdict(Counter), {}
    candidates = defaultdict(dict)
    for path, checksum in label_proof["sources"].items():
        assert sha(path) == checksum
        shard = depth.read(path)
        assert shard["plan"] == label_proof["plan"] and sha(shard["coverage"]) == shard["coverage_sha256"]
        sources.update({path: checksum, shard["coverage"]: shard["coverage_sha256"]})
        with np.load(shard["coverage"], allow_pickle=False) as file:
            for row, grid in zip(shard["rows"], file["coverage"], strict=True):
                if row["camera"] != WRIST:
                    continue
                ep, frame = row["episode"], row["frame"]
                info = episodes[ep]
                group = row["split"]
                assert info["split"] == group and info["task_index"] == shard["task"]
                tallies[group]["object_wrist_rows"] += 1
                if (ep, frame) not in distances:
                    continue
                tallies[group]["object_rows_with_depth"] += 1
                split, task, quantiles, support = distances[ep, frame]
                assert split == group and task == shard["task"]
                rig = rigs[info["instruction"]]["geometry"]["wrist"]
                coverage = grid.astype(float) / 65535
                points, directions, tiles = surface(coverage, quantiles, support, rig)
                for tile in tiles:
                    key = frame, int(tile)
                    assert key not in candidates[ep]
                    candidates[ep][key] = dict(tile=int(tile), object_fraction=float(coverage[tile]),
                                               target=points[tile].tolist(), ray=directions[tile].tolist())
                tallies[group]["qualified_tiles_before_cap"] += len(tiles)
    return candidates, tallies, sources


def sample(episodes, candidates):
    result = {split: [] for split in SPLITS}
    for ep, found in sorted(candidates.items()):
        if not found:
            continue
        info = episodes[ep]
        frames = defaultdict(list)
        for (frame, _), item in found.items():
            frames[frame].append(item)
        # Spread windows over each trajectory, independent of policy score or depth target value.
        for segment in np.array_split(sorted(frames), min(MAX_FRAMES, len(frames))):
            t = min(map(int, segment), key=lambda f: digest([237, ep, f]))
            items = sorted(frames[t], key=lambda r: digest([237, ep, t, r["tile"]]))[:MAX_TILES]
            result[info["split"]].append(dict(window=dict(episode_index=ep, frame=t, split=info["split"],
                                                          task_index=info["task_index"]), tiles=items))
    return result


def run():
    from v217_visual_proprio_reliability import probe as anchor

    assert not PLAN.exists()
    self_test()
    foreground = masks.BASE / "verified.json"
    label_proof = depth.read(foreground)
    assert label_proof["original_clean_only"] and label_proof["policy_updates"] == label_proof["new_policy_rollouts"] == 0
    calibration = depth.read(camera.CALIBRATION)
    assert not calibration["used_Plus"] and calibration["used_original_clean_proprio_only"]
    assert depth.read(camera.AXES)["signs"] == [-1, -1]
    episodes = {x["episode_index"]: x for x in depth.read(camera.DATASET)["episodes"]}
    distances, depth_sources = verified_depth()
    candidates, tallies, mask_sources = scan(episodes, label_proof, distances, calibration["camera_calibration"])
    rows = sample(episodes, candidates)
    coverage = {split: dict(frames=len(samples), tiles=sum(len(r["tiles"]) for r in samples),
                            episodes=len({r["window"]["episode_index"] for r in samples}),
                            tasks=sorted({r["window"]["task_index"] for r in samples}), inputs=dict(tallies[split]))
                for split, samples in rows.items()}
    files = (Path(__file__), BASE / "PREPARE_CPU.sbatch", foreground, camera.CALIBRATION, camera.AXES, camera.DATASET,
             admitted_depth.BASE / "verified.json", admitted_depth.PLAN, anchor.PLAN)
    plan = dict(utc=now(), original_clean_only=True, new_policy_updates=0, new_rollouts=0, coverage=coverage,
                point=depth.read(anchor.PLAN)["checkpoint"]["receipt"]["sha256"], target="object patch centre in current grip frame, metres",
                masks_supervision_only=True, rows=rows, gate=dict(object_fraction=MIN_OBJECT, depth_span=MAX_DEPTH_SPREAD_M,
                                                                 maximum_grip_distance=MAX_TOOL_DISTANCE_M),
                source_sha256={**{str(p): sha(p) for p in files}, **depth_sources, **mask_sources})
    assert not ({r["window"]["episode_index"] for r in rows["train"]} & {r["window"]["episode_index"] for r in rows["validation"]})
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)
    print("GRIP_RELATIVE_OBJECT_SURFACE", coverage, plan["identity_sha256"], flush=True)


if __name__ == "__main__":
    run()
