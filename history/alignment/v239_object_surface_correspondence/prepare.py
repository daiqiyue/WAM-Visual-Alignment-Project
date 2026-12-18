"""Find metric correspondences across wrist motion using original clean object observations."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from v33.common import ROOT, digest, now, sha, write
from v201_clean_foreground_support import masks
from v227_clean_metric_geometry.depth import read
from v230_gravity_height_readout import screen as camera
from v233_wrist_geometry_transport.check import pixels
from v237_grip_relative_surface import prepare as surface


BASE = Path(__file__).resolve().parent
AGES = (8, 16, 24)
MAX_OBJECT_MOTION = .003
MIN_WRIST_MOTION = .010
MIN_WRIST_ROTATION_DEG = 5.
MAX_MATCH = .018
FOIL_DISTANCE = (.032, .075)


def project(points, origin, rotation, fovy):
    coordinates = (points - origin) @ rotation
    z = -coordinates[:, 2]
    focal = 128 / np.tan(np.deg2rad(fovy / 2))
    uv = 127.5 - focal * np.divide(coordinates[:, :2], z[:, None],
                                   out=np.full((len(z), 2), np.nan), where=z[:, None] > 1e-8)
    visible = (z > 0) & np.isfinite(uv).all(axis=1) & ((uv >= -.5) & (uv < 255.5)).all(axis=1)
    c, _ = pixels()
    x = np.argmin(abs(uv[:, 0, None] - c), axis=1)
    y = np.argmin(abs(uv[:, 1, None] - c), axis=1)
    return y * 14 + x, visible


def self_test():
    r = camera.rays(75.)
    identity = np.eye(3)
    origin = np.zeros(3)
    result, ok = project(r * .2, origin, identity, 75.)
    np.testing.assert_array_equal(result, np.arange(196))
    assert ok.all()
    movement = .2 * (r[51] - r[50])
    result, ok = project(r[[51]] * .2, movement, identity, 75.)
    assert ok[0] and result[0] == 50
    _, hidden = project(-r[[51]] * .2, origin, identity, 75.)
    assert not hidden[0]


def support():
    proof_file = masks.BASE / "verified.json"
    proof = read(proof_file)
    plan = masks.checked()
    assert proof["plan"] == plan["identity_sha256"] and proof["original_clean_only"]
    assert proof["policy_updates"] == proof["new_policy_rollouts"] == 0
    depths, sources = surface.verified_depth()
    cases = {c["replay"]["episode"]: c for t in plan["tasks"] for c in t["cases"]}
    dataset = read(camera.DATASET)
    episodes = {e["episode_index"]: e for e in dataset["episodes"]}
    calibrations = read(camera.CALIBRATION)
    assert not calibrations["used_Plus"] and read(camera.AXES)["signs"] == [-1, -1]
    rig = calibrations["camera_calibration"]
    tracked = defaultdict(dict)
    for path, d in proof["sources"].items():
        assert sha(path) == d
        shard = read(path)
        assert shard["plan"] == proof["plan"] and sha(shard["coverage"]) == shard["coverage_sha256"]
        sources.update({path: d, shard["coverage"]: shard["coverage_sha256"]})
        with np.load(shard["coverage"], allow_pickle=False) as archive:
            for sample, coverage in zip(shard["rows"], archive["coverage"], strict=True):
                ep, t, obj = (sample[k] for k in ("episode", "frame", "object"))
                if sample["camera"] != surface.WRIST or (ep, t) not in depths:
                    continue
                split, task, depth, flags = depths[ep, t]
                assert split == sample["split"] == episodes[ep]["split"] and task == shard["task"] == episodes[ep]["task_index"]
                camera_rig = rig[episodes[ep]["instruction"]]["geometry"]["wrist"]
                target, _, cells = surface.surface(coverage.astype(float)/65535., depth, flags, camera_rig)
                if len(cells):
                    assert t not in tracked[ep, obj]
                    tracked[ep, obj][t] = (target, cells)
    links = (proof_file, masks.PLAN, camera.DATASET, camera.CALIBRATION, camera.AXES, Path(__file__),
             surface.BASE/"plan.json", Path(surface.__file__))
    sources.update({str(p): sha(p) for p in links})
    return episodes, cases, rig, tracked, sources


def read_states(ep, cases, episodes, sources):
    import pyarrow.parquet as pq

    scope = cases[ep]
    reg = Path(scope["registration"])
    source = ROOT / scope["replay"]["original_parquet"]
    assert sha(reg) == scope["registration_sha256"] and sha(source) == scope["replay"]["parquet_sha256"]
    sources.update({str(reg): sha(reg), str(source): sha(source)})
    record = read(reg)
    assert record["episode"] == ep and record["split"] == episodes[ep]["split"]
    original = np.asarray(pq.read_table(source, columns=["observation.state"]).column(0).to_pylist())
    assert len(original) == episodes[ep]["length"] and np.isfinite(original).all()
    return original, {r["frame"]: r["replay_object_xyz"] for r in record["rows"] if r["pose_ok"]}


def match(times, old, new, states, camera_rig, tallies):
    t0, t1 = times
    past, current = states[[t0, t1], :6]
    rotations = Rotation.from_rotvec([past[3:], current[3:]])
    travel = float(np.linalg.norm(past[:3] - current[:3]))
    rotation = float(np.rad2deg((rotations[0].inv() * rotations[1]).magnitude()))
    if travel < MIN_WRIST_MOTION and rotation < MIN_WRIST_ROTATION_DEG:
        tallies["small_wrist_motion"] += 1
        return []
    camera_pose = [camera.camera(s, camera_rig) for s in (past, current)]
    old_xyz, new_xyz = (rot.apply(pos) + s[:3] for rot, (pos, _), s in zip(rotations, (old, new), (past, current), strict=True))
    _, current_cells = new
    _, old_cells = old
    origin, matrix = camera_pose[0]
    indices, visible = project(new_xyz[current_cells], origin, matrix, camera_rig["fovy"])
    valid = visible & np.isin(indices, old_cells)
    tallies["destination_tiles"] += len(current_cells)
    tallies["old_object_reprojects"] += int(valid.sum())
    data = []
    for target, src in zip(current_cells[valid], indices[valid], strict=True):
        if src == target:
            tallies["same_index_reprojects"] += 1
            continue
        dist = np.linalg.norm(old_xyz[old_cells] - new_xyz[target], axis=1)
        positive = float(np.linalg.norm(old_xyz[src] - new_xyz[target]))
        if positive > MAX_MATCH:
            continue
        reverse, good = project(old_xyz[[src]], *camera_pose[1], camera_rig["fovy"])
        if not good[0] or reverse[0] != target:
            continue
        tallies["metric_cycle_matches"] += 1
        foils = np.flatnonzero((dist >= FOIL_DISTANCE[0]) & (dist <= FOIL_DISTANCE[1]))
        if not len(foils):
            continue
        # Closest valid 3D distractor on the very same physical object.
        k = foils[np.argmin(dist[foils])]
        data.append(dict(current=int(target), old_positive=int(src), old_hard_negative=int(old_cells[k]),
                         positive_metres=positive, negative_metres=float(dist[k])))
    return data


def run():
    self_test()
    episodes, cases, calibrated, tracks, sources = support()
    output = BASE / "plan.json"
    assert not output.exists()
    states, accepted, counts = {}, defaultdict(list), defaultdict(Counter)
    for (ep, obj), observations in sorted(tracks.items()):
        info = episodes[ep]
        split = info["split"]
        tallies = counts[split]
        candidates = [(t, t + age) for t in sorted(observations) for age in AGES if t + age in observations]
        if not candidates:
            continue
        if ep not in states:
            states[ep] = read_states(ep, cases, episodes, sources)
        pose, xyz = states[ep]
        rig = calibrated[info["instruction"]]["geometry"]["wrist"]
        for t0, t1 in candidates:
            assert obj in xyz[t0] and obj in xyz[t1]
            tallies["same_object_view_pairs"] += 1
            movement = float(np.linalg.norm(np.asarray(xyz[t0][obj]) - np.asarray(xyz[t1][obj])))
            if movement > MAX_OBJECT_MOTION:
                tallies["moving_object"] += 1
                continue
            pairs = match((t0, t1), observations[t0], observations[t1], pose, rig, tallies)
            if pairs:
                tiles = sorted(pairs, key=lambda x: digest([239, ep, t0, t1, x["current"]]))[:4]
                accepted[ep].append(dict(episode=ep, split=split, task=info["task_index"], object=obj,
                                         previous_frame=t0, current_frame=t1, object_centre_motion_m=movement, tiles=tiles))
    rows = {k: [] for k in ("train", "validation")}
    for ep, items in sorted(accepted.items()):
        selection = sorted(items, key=lambda x: digest([239, ep, x["object"], x["previous_frame"], x["current_frame"]]))[:6]
        rows[episodes[ep]["split"]].extend(selection)
    coverage = {split: dict(pairs=len(seq), episodes=len({r["episode"] for r in seq}), tasks=sorted({r["task"] for r in seq}),
                            tile_pairs=sum(len(r["tiles"]) for r in seq), counts=dict(counts[split])) for split,seq in rows.items()}
    assert not ({r["episode"] for r in rows["train"]} & {r["episode"] for r in rows["validation"]})
    proof = dict(utc=now(), original_clean_only=True, existing_actual_frames=True, policy_updates=0, new_rollouts=0,
                 ages=list(AGES), max_object_motion_m=MAX_OBJECT_MOTION, max_match_m=MAX_MATCH, foil_distance_m=list(FOIL_DISTANCE),
                 min_wrist_motion_metres=MIN_WRIST_MOTION, min_wrist_rotation_deg=MIN_WRIST_ROTATION_DEG,
                 source_sha256=sources, coverage=coverage, rows=rows)
    proof["identity_sha256"] = digest(proof)
    write(output, proof)
    print("GRIP_OBJECT_SURFACE_CORRESPONDENCE", coverage, proof["identity_sha256"], flush=True)


if __name__ == "__main__":
    run()
