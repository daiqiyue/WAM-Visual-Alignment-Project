"""Measure simultaneous visual evidence and physical goal labels in clean LIBERO."""

from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np

from ..camera_geometry_gate.qualify import ALIGN, read, sha, write


HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
LOCK = HERE / "execution.json"
RAW = ALIGN / "v318_original_grasp_events/plan.json"
SPLIT = WEEK / "camera_geometry_gate/clean_qualification_lock.json"
SCENE = WEEK / "scene_visual/GPU_7557977/models.json"
KNOWN_VALIDATION = SCENE.with_name("validation_predictions.json")
ENCODER = ALIGN / "assets/facebook/dinov2-with-registers-base"
POSE = ALIGN / "v142_projected_grasp/completed.json"
FRAMES = 12
POINTS = np.linspace(-.04, .04, 3)
PATCHES = np.array([2, 6, 11])
WORLD_OFFSETS = np.array([(x, y, 0.) for y in POINTS for x in POINTS])
SAMPLES = HERE / "samples"


def freeze():
    raw, split = read(RAW), read(SPLIT)
    assert raw["original_clean_only"] and raw["physical_offset"] == 1
    assert split["original_clean_only"] and split["plus_rows"] == 0
    scene = read(SCENE.with_name("verified.json"))
    assert all(scene["assets"][str(p)] == sha(p) for p in (SCENE, KNOWN_VALIDATION))
    files = [Path(__file__), HERE/"fit.py", HERE/"protocol.md", HERE/"EXTRACT.sbatch",
             HERE/"VERIFY_AND_DISPATCH.sbatch", HERE/"FIT.sbatch", RAW, SPLIT, SCENE,
             POSE, KNOWN_VALIDATION, SCENE.with_name("verified.json"), ENCODER/"config.json", ENCODER/"model.safetensors",
             WEEK/"grasp_offset_transfer/visual_fit.py", WEEK/"scene_visual/vision.py",
             WEEK/"background_carry_correction/early_visual.py", ALIGN/"v149_background_contact_replay/replay.py",
             ALIGN/"v318_original_grasp_events/labels.py", ALIGN/"v315_raw_camera_probe_recovery/extract.py"]
    tasks = {}
    for task, spec in raw["tasks"].items():
        files.append(Path(spec["bddl"]))
        records = []
        for partition in ("train", "validation"):
            ids = set(split["tasks"][task][partition])
            cohort = [r for r in spec["records"] if r["episode"] in ids]
            assert {r["episode"] for r in cohort} == ids and all(r["split"] == partition for r in cohort)
            records.extend(cohort)
        assert "libero_10/" in spec["url"].lower() and "libero-plus" not in spec["url"].lower()
        tasks[task] = dict(spec, records=records)
    counts = [sum(r["split"] == split_name for t in tasks.values() for r in t["records"])
              for split_name in ("train", "validation")]
    assert counts == [308, 70]
    write(LOCK, dict(sources={str(p): sha(p) for p in files}, tasks=tasks, episodes=counts,
                     frames_per_episode=FRAMES, physical_offset=1, plus_training_inputs=0,
                     arms=["proprio_time", "fixed_image_grid", "receiver_aligned"]))
    print("Frozen original clean episodes", counts, sha(LOCK), flush=True)


def locked():
    plan = read(LOCK)
    assert plan["plus_training_inputs"] == 0 and plan["physical_offset"] == 1
    assert all(sha(Path(name)) == value for name, value in plan["sources"].items())
    return plan


def samples(n):
    indexes = np.linspace(0, n - 2, FRAMES).round().astype(int)
    assert len(set(indexes)) == FRAMES
    return indexes


def anchor_name(goal, indexes):
    target = goal[-1]
    if target in indexes:
        return target
    assert len(goal) == 2, (goal, list(indexes))
    (related,) = [name for name in indexes if name.startswith(target + "_")]
    return related


def raw_rgb(group, i):
    return [np.ascontiguousarray(group[f"obs/{name}"][i][::-1, ::-1])
            for name in ("agentview_rgb", "eye_in_hand_rgb")]


def episode(env, trace_factory, spec, record, raw, vision, camera, scene, first_reference):
    from robosuite.utils.transform_utils import quat2axisangle
    from v318_original_grasp_events import labels
    from ..grasp_offset_transfer.visual_fit import sha_frame
    from ..scene_visual.vision import estimate, features

    xml = raw.attrs["model_file"]
    if isinstance(xml, bytes):
        xml = xml.decode()
    env.reset_from_xml_string(labels.probe.relocated(xml, labels.probe.mine.VENDOR/"libero/libero"))
    trace = trace_factory(env)
    goals = list(map(tuple, trace.goals))
    indexes = {model["name"]: i for i, model in enumerate(scene)}
    receiver_ids = [indexes[anchor_name(goal, indexes)] for goal in goals]
    actions = raw["actions"][:]
    states = raw["states"]
    proof = labels.ROOT / record["source_input"]
    assert sha(proof) == record["source_input_sha256"]
    with np.load(proof, allow_pickle=False) as registry:
        np.testing.assert_array_equal(registry["expert_actions"], actions[registry["raw_frames"]])
    poses = np.c_[raw["obs/ee_states"][:], raw["obs/gripper_states"][:]].astype(np.float32)
    assert len(actions) == len(states) == len(poses) and poses.shape[1] == 8
    assert len(goals) >= 1 and states.shape[1] == len(env.get_sim_state())
    starting_images = raw_rgb(raw, 0)
    assert all(image.shape == (128, 128, 3) for image in starting_images)
    first_grid = vision.grid(starting_images)
    first_points = estimate(first_grid, poses[0], camera, scene, "dino")
    if record["split"] == "validation":
        np.testing.assert_allclose(first_points, first_reference, rtol=0., atol=2e-6)
    anchors = first_points[receiver_ids]
    point_clouds = [p + WORLD_OFFSETS for p in anchors]
    batch, fixed, aligned, failures = [], [], [], []
    for i in samples(len(states)):
        frame = int(i)
        obs = env.set_init_state(states[frame+1])
        physical = np.r_[obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"].copy()),
                         obs["robot0_gripper_qpos"]]
        if not labels.qualified(physical, poses[frame], spec["limits"]):
            failures.append(frame)
            continue
        truth = [int(env.env._eval_predicate(goal)) for goal in goals]
        images = starting_images if not frame else raw_rgb(raw, frame)
        grid = first_grid if not frame else vision.grid(images)
        full = grid[:, PATCHES[:, None], PATCHES, :].transpose(1, 2, 0, 3).ravel()
        matching = [features(grid, poses[frame], camera, points).ravel() for points in point_clouds]
        assert full.shape == (576,) and all(x.shape == full.shape for x in matching)
        tag = sha_frame(np.stack(images), poses[frame])
        for goal, y, sample in zip(goals, truth, matching, strict=True):
            batch.append(dict(episode=record["episode"], split=record["split"], frame=frame, state=frame+1,
                              role="/".join(goal), label=y, proprio=poses[frame].tolist(), rgb_sha256=tag))
            fixed.append(full)
            aligned.append(sample)
    assert batch and any(x["frame"] == 0 for x in batch), record["episode"]
    return batch, fixed, aligned, failures


def run(task):
    import h5py
    from ..background_carry_correction.early_visual import RetryRangeFile
    from ..grasp_offset_transfer.visual_fit import Vision, load_calibration, setup
    from ..scene_visual.validate import Trace, labels, prepare_simulator_logging

    design = locked()
    allocation = setup()
    dest = SAMPLES / f"task_{task}_GPU_{allocation['JobId']}"
    dest.mkdir(parents=True)
    prepare_simulator_logging(dest)
    spec = design["tasks"][str(task)]
    sys.path.insert(0, str(labels.probe.mine.VENDOR))
    import os
    os.environ["LIBERO_CONFIG_PATH"] = str(labels.ROOT/"phase1/configs/libero")
    from libero.libero.envs.env_wrapper import ControlEnv

    model = Vision()
    camera, scene = load_calibration()[task], read(SCENE)[str(task)]
    validation = read(KNOWN_VALIDATION)
    env = ControlEnv(spec["bddl"], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    env.seed(7)
    rows, fixed, aligned, excluded = [], [], [], {}
    try:
        with RetryRangeFile(spec["url"], byte_limit=1280*1024**2) as stream, h5py.File(stream, "r") as h5:
            for record in sorted(spec["records"], key=lambda r: r["episode"]):
                raw = h5["data"][record["raw_demo"]]
                known = validation.get(str(record["episode"]))
                data, image, geom, failures = episode(env, Trace, spec, record, raw, model, camera, scene,
                                                      known["dino"] if known else None)
                rows.extend(data)
                fixed.extend(image)
                aligned.extend(geom)
                if failures:
                    excluded[str(record["episode"])] = failures
                print("Verified clean goal frames", task, record["episode"],
                      len({r["frame"] for r in data}), stream.downloaded, flush=True)
            downloaded = stream.downloaded
    finally:
        env.close()
    gold = {r["episode"] for r in spec["records"]}
    assert {r["episode"] for r in rows} == gold
    retained = len({(r["episode"], r["frame"]) for r in rows})
    requested = FRAMES*len(gold)
    assert retained + sum(map(len, excluded.values())) == requested
    observations = dest / "timesteps.json"
    arrays = dest / "descriptors.npz"
    write(observations, rows)
    np.savez_compressed(arrays, fixed=np.asarray(fixed, np.float16), aligned=np.asarray(aligned, np.float16))
    write(dest/"verified.json", dict(lock=sha(LOCK), task=task, episodes=len(gold), kept_frames=retained,
          requested_frames=requested, excluded_frames=excluded, role_rows=len(rows), downloaded_bytes=downloaded,
          assets={str(p): sha(p) for p in (observations, arrays)}, plus_training_inputs=0, policy_rollouts=0,
          eligible=retained/requested >= .95))
    print("Verified original clean task", task, retained, requested, len(rows), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "extract"))
    parser.add_argument("task", type=int, nargs="?")
    args = parser.parse_args()
    freeze() if args.mode == "freeze" else run(args.task)
