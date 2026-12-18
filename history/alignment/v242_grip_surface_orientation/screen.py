"""Read clean local surface orientation from the frozen native action memory."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v201_clean_foreground_support import masks
from v227_clean_metric_geometry.depth import read
from v227_clean_metric_geometry.recovery.depth_readout import coefficient
from v237_grip_relative_surface import prepare as parent


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
SPLITS = ("train", "validation")
MAX_RESIDUAL = .004
MIN_PLANE_SPAN = .009
MAX_NEIGHBOR_DISTANCE = .055
MIN_VIEW_COS = .25
MIN_LOO_COS = np.cos(np.deg2rad(20))
MIN_SUPPORT = 6
MIN_HELD_EPISODES = 20


def principal_plane(points):
    mean = points.mean(0)
    _, extent, axes = np.linalg.svd(points - mean, full_matrices=False)
    return mean, extent / np.sqrt(len(points)), axes[-1]


def estimate(points, origin):
    """Return a view-facing normal only on a stable, nondegenerate local plane."""
    mean, extent, normal = principal_plane(points)
    if extent[1] < MIN_PLANE_SPAN or extent[2] > MAX_RESIDUAL:
        return None
    if np.dot(normal, origin - mean) < 0:
        normal = -normal
    if np.dot(normal, origin - mean) < MIN_VIEW_COS * np.linalg.norm(origin - mean):
        return None
    if any(abs(np.dot(principal_plane(np.delete(points, j, axis=0))[2], normal)) < MIN_LOO_COS
           for j in range(len(points))):
        return None
    return normal


def check_geometry():
    xy = np.array([(x, y) for y in (-.018, 0, .018) for x in (-.018, 0, .018)])
    plane = np.c_[xy, .24 + .4*xy[:, 0] - .3*xy[:, 1]]
    expected = np.array([.4, -.3, -1.])
    np.testing.assert_allclose(estimate(plane, np.zeros(3)), expected / np.linalg.norm(expected), atol=1e-12)
    toward = np.array([.1, 0, .4])
    np.testing.assert_allclose(estimate(plane, toward), -expected / np.linalg.norm(expected), atol=1e-12)
    assert estimate(plane + np.eye(9)[:, :1]*[0, 0, .06], np.zeros(3)) is None
    assert estimate(np.c_[xy[:, 0], np.zeros(9), np.ones(9)], np.zeros(3)) is None


def freeze():
    assert not PLAN.exists()
    check_geometry()
    proof_path = parent.BASE / "verified_readout.json"
    proof = read(proof_path)
    assert proof["original_clean_only"] and proof["new_policy_updates"] == proof["scored_rollouts"] == 0
    foreground = masks.BASE / "verified.json"
    camera = parent.camera
    sources = (Path(__file__), BASE / "SCREEN_CPU.sbatch", proof_path, foreground, camera.CALIBRATION, camera.DATASET)
    plan = dict(utc=now(), only_original_clean=True, target="view-facing local normal in current gripper coordinates",
                minimum_same_object_tiles=MIN_SUPPORT, maximum_residual_m=MAX_RESIDUAL,
                minimum_minor_plane_span_m=MIN_PLANE_SPAN, maximum_neighbor_distance_m=MAX_NEIGHBOR_DISTANCE,
                minimum_facing_cosine=MIN_VIEW_COS, minimum_leave_one_out_cosine=float(MIN_LOO_COS),
                minimum_held_episodes=MIN_HELD_EPISODES, reference="v237 first action reader on native 784",
                sources={**proof["sources"], **{str(p): sha(p) for p in sources}})
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)
    print("locked surface orientation", plan["identity_sha256"], flush=True)


def build(rows, archive):
    check_keys = {
        "episodes": [w["episode_index"] for w, _ in rows],
        "task": [w["task_index"] for w, _ in rows],
        "targets": [p["target"] for _, p in rows],
        "tiles": [p["tile"] for _, p in rows],
    }
    for name, expected in check_keys.items():
        np.testing.assert_array_equal(archive[name], expected)
    return {(w["episode_index"], w["frame"], p["tile"]): (i, p["target"]) for i, (w, p) in enumerate(rows)}


def targets(wanted, rigs, episodes, distances):
    found = {}
    coverage = read(masks.BASE / "verified.json")
    assert coverage["original_clean_only"]
    frames = {(ep, frame) for ep, frame, _ in wanted}
    for path, checksum in coverage["sources"].items():
        assert sha(path) == checksum
        shard = read(path)
        assert sha(shard["coverage"]) == shard["coverage_sha256"]
        with np.load(shard["coverage"], allow_pickle=False) as data:
            grids = data["coverage"]
        for row, raw in zip(shard["rows"], grids, strict=True):
            key = row["episode"], row["frame"]
            if row["camera"] != parent.WRIST or key not in frames:
                continue
            ep, frame = key
            info = episodes[ep]
            split, task, quantiles, support = distances[key]
            assert split == row["split"] == info["split"] and task == info["task_index"]
            rig = rigs[info["instruction"]]["geometry"]["wrist"]
            origin, _ = parent.grip_rays(rig)
            xyz, _, tiles = parent.surface(raw.astype(float) / 65535, quantiles, support, rig)
            indices = np.stack(np.divmod(tiles, 14), axis=1)
            for grid, tile in zip(indices, tiles, strict=True):
                match = (ep, frame, int(tile))
                if match not in wanted:
                    continue
                index, old = wanted[match]
                np.testing.assert_allclose(xyz[tile], old, atol=1e-9)
                near = ((np.abs(indices - grid).max(1) <= 1) &
                        (np.linalg.norm(xyz[tiles] - xyz[tile], axis=1) <= MAX_NEIGHBOR_DISTANCE))
                if near.sum() < MIN_SUPPORT:
                    continue
                normal = estimate(xyz[tiles[near]], origin)
                if normal is not None:
                    assert index not in found
                    found[index] = normal
    return found


def data_subset(archive, found):
    indices = sorted(found)
    return dict(**{k: v[indices] for k, v in archive.items()},
                normal=np.reshape([found[i] for i in indices], (-1, 3)))


def designs(data):
    geometry = data["geometry"]
    return dict(geometry=geometry, correct_visual=np.c_[geometry, data["visual"]],
                shifted_visual=np.c_[geometry, data["shifted"]],
                verified_center_3d=np.c_[geometry, 10*data["targets"]])


def metrics(train, valid):
    _, inverse, counts = np.unique(train["episodes"], return_inverse=True, return_counts=True)
    mass = 1 / counts[inverse]
    fits = {arm: np.stack([coefficient(matrix, output, mass) for output in train["normal"].T], axis=1)
            for arm, matrix in designs(train).items()}
    errors = {}
    for name, matrix in designs(valid).items():
        xyz = matrix @ fits[name]
        direction = xyz / np.maximum(np.linalg.norm(xyz, axis=1, keepdims=True), 1e-10)
        cosine = np.sum(direction * valid["normal"], axis=1)
        errors[name] = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
    episodes = np.unique(valid["episodes"])
    means = {name: np.array([values[valid["episodes"] == ep].mean() for ep in episodes])
             for name, values in errors.items()}
    draws = np.random.default_rng(242).integers(0, len(episodes), (10000, len(episodes)))
    comparisons = {}
    for reference in (k for k in means if k != "correct_visual"):
        delta = means["correct_visual"] - means[reference]
        comparisons[reference] = dict(candidate_minus_reference_deg=float(delta.mean()),
                                      episode_95_deg=np.quantile(delta[draws].mean(1), [.025, .975]).tolist())
    return dict(angular_deg={k: float(v.mean()) for k,v in means.items()}, paired_vs=comparisons)


def run():
    assert not (BASE / "verified.json").exists()
    plan = read(PLAN)
    assert plan["identity_sha256"] == digest({k: v for k,v in plan.items() if k != "identity_sha256"})
    assert all(sha(path) == digest_expected for path, digest_expected in plan["sources"].items())
    proof = read(parent.BASE / "verified_readout.json")
    actor_plan = read(parent.PLAN)
    camera = parent.camera
    rigs = read(camera.CALIBRATION)
    assert rigs["used_original_clean_proprio_only"] and not rigs["used_Plus"]
    episodes = {e["episode_index"]: e for e in read(camera.DATASET)["episodes"]}
    distances, sources = parent.verified_depth()
    parts = {}
    for split in SPLITS:
        source, = (Path(p) for p in proof["sources"] if Path(p).name == f"{split}.npz")
        with np.load(source, allow_pickle=False) as data:
            archived = {k: data[k] for k in data.files}
        rows = [(sample["window"], item) for sample in actor_plan["rows"][split] for item in sample["tiles"]]
        wanted = build(rows, archived)
        assert len(wanted) == len(rows)
        normal = targets(wanted, rigs["camera_calibration"], episodes, distances)
        parts[split] = data_subset(archived, normal)
        print(split, len(normal), len(set(parts[split]["episodes"])), flush=True)
    train, held = [parts[k] for k in SPLITS]
    assert not set(train["episodes"]) & set(held["episodes"])
    coverage = {k: dict(tiles=len(v["normal"]), episodes=len(set(v["episodes"])), tasks=sorted(set(v["task"].tolist())))
                for k,v in parts.items()}
    enough = coverage["train"]["episodes"] >= 20 and coverage["validation"]["episodes"] >= MIN_HELD_EPISODES
    result = metrics(train, held) if enough else None
    supported = enough and all(result["paired_vs"][arm]["episode_95_deg"][1] < 0
                               for arm in ("geometry", "shifted_visual"))
    write(BASE / "verified.json", dict(utc=now(), status="completed", plan=plan["identity_sha256"],
          coverage=coverage, metrics=result, supported=bool(supported), only_original_clean=True,
          policy_updates=0, scored_rollouts=0, shared_writes=0, depth_receipts=sources))
    print(coverage, result, "readout qualified:", supported, flush=True)


if __name__ == "__main__":
    import sys
    freeze() if sys.argv[1:] == ["--freeze"] else run()
