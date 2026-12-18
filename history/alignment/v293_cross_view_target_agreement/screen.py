"""Test if a common workspace hypothesis improves target localization from unchanged clean observations."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from v33.common import ROOT, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v182_joint_object_localization.probe import GRID, predict, ridge, visual_design, weight_by_episode
from v227_clean_metric_geometry.depth import read
from v230_gravity_height_readout import screen as camera
from v246_pregrasp_target_localization import measure
from v248_wrist_target_residual.qualify import residual_fit


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
RESULT = BASE / "verified.json"
ARCHIVE = measure.BASE / "comparison_GPU_7221536"
PLANES = ROOT / "alignment/v233_wrist_geometry_transport/verified.json"
HEIGHTS = (0., .025, .05, .075, .1, .15, .2, .25)
VIEWS = measure.CAMERAS
ENCODERS = ("native", "dinov2")
SCALE = 56
SHIFT = (5, 7)
METHODS = ("independent", "overlap_only", "joint_pose", "joint_visual", "shifted_partner")


def project(points, origin, rotation, fovy):
    position = (points - origin) @ rotation
    distance = -position[:, 2]
    positive = distance > 1e-8
    focal = .5 / np.tan(np.deg2rad(fovy / 2))
    uv = .5 - focal * position[:, :2] / np.where(positive, distance, 1)[:, None]
    visible = positive & ((uv >= 0) & (uv < 1)).all(axis=1)
    return uv, visible


def sample(score, uv):
    return map_coordinates(score.reshape(14, 14), (uv * 14 - .5).T[::-1], order=1,
                           mode="nearest", prefilter=False)


def hypotheses(state, rig, table, heights, grid_size):
    external = rig["external"]
    wrist = rig["wrist"]
    anchor = np.asarray(external["world_xyz"])
    rotation = np.asarray(external["world_rotation"])
    grid = (np.arange(grid_size) + .5) / grid_size
    uv = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    slope = 2 * np.tan(np.deg2rad(external["fovy"] / 2)) * (.5 - uv)
    rays = np.column_stack((slope, -np.ones(len(uv)))) @ rotation.T
    vertical = rays[:, 2]
    depth = np.divide(table + heights - anchor[2], vertical[:, None], where=abs(vertical[:, None]) > 1e-8,
                      out=np.full((len(uv), len(heights)), -1.))
    visible_depth = (depth >= .07) & (depth <= 2.)
    points = anchor + (rays[:, None] * depth[..., None])[visible_depth]
    e = np.repeat(uv, visible_depth.sum(axis=1), axis=0)
    origin, orientation = camera.camera(state, wrist)
    w, visible = project(points, origin, orientation, wrist["fovy"])
    return points[visible], (e[visible], w[visible])


def self_test():
    origin = np.array([0., 0., 1.])
    rotation = np.eye(3)
    r = dict(world_xyz=origin, world_rotation=rotation, fovy=75.)
    w = dict(grip_to_camera_in_hand=np.zeros(3), hand_to_camera_rotation=rotation, fovy=75.)
    points, (left, right) = hypotheses(np.r_[origin, np.zeros(3)], dict(external=r, wrist=w),
                                       .5, np.array([0.]), 14)
    np.testing.assert_allclose(left, GRID)
    np.testing.assert_allclose(right, GRID)
    np.testing.assert_allclose(points[:, 2], .5)
    np.testing.assert_allclose(sample(np.arange(196, dtype=float), right), np.arange(196))
    bad = project(np.array([[0., 0., 2.]]), origin, rotation, 75.)
    assert not bad[1].any()


def freeze():
    assert not PLAN.exists()
    self_test()
    for job in ("7219040", "7221536", "7221537"):
        slurm_done(job)
    data, planes, calibrated = map(read, (measure.PLAN, PLANES, camera.CALIBRATION))
    assert data["original_clean_only"] and planes["original_clean_only"] and not calibrated["used_Plus"]
    assert read(camera.AXES)["signs"] == [-1, -1]
    old = read(ARCHIVE / "completed.json")
    assert old["frozen_native_checkpoint_verified"] and old["frozen_dino_verified"]
    assert old["new_policy_updates"] == old["new_rollouts"] == old["shared_bytes_written"] == 0
    for f, checksum in old["sources"].items():
        assert sha(f) == checksum
    sources = [Path(__file__), BASE / "CPU.sbatch", measure.PLAN, Path(measure.__file__), PLANES,
               camera.CALIBRATION, camera.AXES, camera.DATASET, Path(camera.__file__),
               measure.BASE / "verified_comparison.json",
               ARCHIVE / "completed.json", *(Path(f) for f in old["sources"])]
    locked = dict(utc=now(), original_clean_only=True, data_plan=data["identity_sha256"],
                  no_plus_fitting=True, no_physical_or_image_augmentation=True, split_unit="original episode",
                  heights_above_training_table_m=list(HEIGHTS), external_grid=SCALE, shifted_partner=list(SHIFT),
                  methods=list(METHODS), models=list(ENCODERS), support="both original registered views",
                  primary="episode-macro mean pixel error across the two original views",
                  gate="DINOv2 joint improves over independent and shifted partner at paired upper 95% below zero, >=20 episodes",
                  sources={str(f): sha(f) for f in sources})
    locked["identity_sha256"] = digest(locked)
    write(PLAN, locked)


def fit(encoder, views, states, features):
    train, val = states
    result = []
    for k, view in enumerate(VIEWS):
        ids = [i for i, row in enumerate(views) if view in row["views"]]
        episode = np.array([views[i]["window"]["episode_index"] for i in ids])
        centres = np.array([views[i]["views"][view]["target"]["center"] for i in ids])
        targets = np.exp(-np.square(centres[:, None] - GRID).sum(-1) / (2 * (.65 / 14)**2))
        fit_prior = ridge(train[ids], targets, weight_by_episode(episode), .1)
        fit_image = residual_fit(train[ids], targets, features[0][encoder][ids, k].astype(np.float32), episode)
        design = visual_design(features[1][encoder][:, k].astype(np.float32))
        result.append((predict(val, fit_prior), predict(design.reshape(-1, 192), fit_image).reshape(len(val), 196)))
    return result


def locations(pose, visual, uv, shift):
    combined = [a+b for a, b in zip(pose, visual, strict=True)]
    independent = np.array([GRID[m.argmax()] for m in combined])
    if not len(uv[0]):
        return {k: independent for k in METHODS}
    joint_xy = np.asarray(uv)

    def votes(maps):
        return np.array([np.maximum(sample(field, coords), 0)
                         for field, coords in zip(maps, joint_xy, strict=True)])

    def agreement(maps):
        scores = votes(maps)
        scores /= np.maximum(scores.max(axis=1, keepdims=True), 1e-8)
        return np.prod(scores + .01, axis=0).argmax()

    overlap = joint_xy[np.arange(2), votes(combined).argmax(axis=1)]
    shift_fields = [a + np.roll(b.reshape(14, 14), shift, axis=(0, 1)).ravel()
                    for a, b in zip(pose, visual, strict=True)]
    shifted = [joint_xy[i, agreement([combined[0], shift_fields[1]] if i == 0 else
                                     [shift_fields[0], combined[1]])] for i in range(2)]
    return dict(independent=independent, overlap_only=overlap, joint_pose=joint_xy[:, agreement(pose)],
                joint_visual=joint_xy[:, agreement(combined)], shifted_partner=np.stack(shifted))


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        if all(e is not None for e in row["error_px"]["independent"]):
            groups[row["episode"]].append(row)
    assert groups
    means = {m: np.array([np.mean([r["error_px"][m] for r in items]) for items in groups.values()]) for m in METHODS}
    draws = np.random.default_rng(293).integers(len(groups), size=(10000, len(groups)))
    intervals = {m: np.quantile((means["joint_visual"] - means[m])[draws].mean(1), [.025, .975]).tolist()
                 for m in METHODS if m != "joint_visual"}
    output = dict(episodes=len(groups), windows=sum(map(len,groups.values())),
                  mean_px={k:float(x.mean()) for k,x in means.items()}, joint_minus_paired_95_px=intervals)
    output["passes"] = (len(groups) >= 20 and
                        all(intervals[k][1] < 0 for k in ("independent", "shifted_partner")))
    return output


def run():
    self_test()
    locked = read(PLAN)
    assert not RESULT.exists()
    assert locked["identity_sha256"] == digest({k:v for k,v in locked.items() if k!="identity_sha256"})
    assert all(sha(f) == h for f,h in locked["sources"].items())
    setup, measured, planes = map(read, (camera.CALIBRATION, camera.DATASET, PLANES))
    episodes = {item["episode_index"]:item for item in measured["episodes"]}
    windows = read(measure.PLAN)["rows"]
    train, hold = (windows[s] for s in measure.SPLITS)
    states, features = [], []
    for split in measure.SPLITS:
        with np.load(ARCHIVE / f"{split}.npz", allow_pickle=False) as data:
            states.append(data["states"])
            features.append({e:data[e] for e in ENCODERS})
    assert not {r["window"]["episode_index"] for r in train} & {r["window"]["episode_index"] for r in hold}
    for part, frame_states in zip(measure.SPLITS, states, strict=True):
        for row, state in zip(windows[part], frame_states, strict=True):
            ep, task = (row["window"][k] for k in ("episode_index","task_index"))
            assert episodes[ep]["split"] == part and task == episodes[ep]["task_index"]
            np.testing.assert_array_equal(state[:10], np.eye(10)[task])
    fitted = {name: fit(name,train,states,features) for name in ENCODERS}
    rows = {name:[] for name in ENCODERS}
    for i, (row, state) in enumerate(zip(hold, states[1], strict=True)):
        episode, task, frame = (row["window"][k] for k in ("episode_index", "task_index", "frame"))
        rig = setup["camera_calibration"][episodes[episode]["instruction"]]["geometry"]
        floor = planes["training_plane_medians"][str(task)]["world_z"]
        points, uv = hypotheses(state[10:16], rig, floor, np.asarray(locked["heights_above_training_table_m"]),
                                locked["external_grid"])
        expected = [np.array(row["views"][v]["target"]["center"]) if v in row["views"] else None for v in VIEWS]
        for encoder, maps in fitted.items():
            pose = [p[i] for p,_ in maps]
            visual = [v[i] for _,v in maps]
            xy = locations(pose,visual,uv,locked["shifted_partner"])
            error = {k:[None if t is None else float(256*np.linalg.norm(result[j]-t))
                        for j,t in enumerate(expected)] for k,result in xy.items()}
            oracle = None if any(e is None for e in expected) or not len(points) else float(
                128*np.min(np.linalg.norm(uv[0]-expected[0],axis=1)+np.linalg.norm(uv[1]-expected[1],axis=1)))
            rows[encoder].append(dict(episode=episode,task=task,frame=frame,shared_hypotheses=len(points),
                                      oracle_px=oracle,error_px=error,xy={k:v.tolist() for k,v in xy.items()}))
    result = {e:summarize(r) for e,r in rows.items()}
    for encoder in ENCODERS:
        reference = read(measure.BASE / "verified_comparison.json")["results"][encoder]
        for i, v in enumerate(VIEWS):
            lookup = defaultdict(list)
            for r in rows[encoder]:
                error = r["error_px"]["independent"][i]
                if error is not None:
                    lookup[r["episode"]].append(error)
            mean = np.mean([np.mean(win) for win in lookup.values()])
            np.testing.assert_allclose(mean, reference[v]["localization_px"]["mean"]["with_visual"], atol=1e-10,rtol=0)
    write(RESULT, dict(utc=now(),plan=locked["identity_sha256"],only_original_clean=True,policy_updates=0,
                       new_rollouts=0,shared_writes=0,metrics=result,rows=rows))
    print(result, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    {"freeze": freeze, "run": run}[parser.parse_args().stage]()
