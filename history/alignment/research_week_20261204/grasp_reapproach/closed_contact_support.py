"""Inventory time-aligned contact labels in the original clean demonstrations."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from . import carry_check


HERE = Path(__file__).resolve().parent
ALIGN = HERE.parents[1]
ROOT = ALIGN.parent
GRASP = ALIGN / "v318_original_grasp_events"
LOCK = HERE / "closed_contact_support_lock.json"
CHUNK = 8
MIN_CLOSE = 16


def freeze():
    original = read(GRASP / "plan.json")
    validation = read(GRASP / "verified.json")
    assert original["original_clean_only"] and original["physical_offset"] == 1
    assert original["holdout_not_opened"] and validation["plan"] == original["identity_sha256"]
    assert validation["original_clean_only"] and validation["no_policy_updates"]
    assert all(sha(Path(path)) == digest for path, digest in original["source_sha256"].items())
    assert all(sha(Path(path)) == digest for path, digest in validation["sources"].items())
    entries = [record for task in original["tasks"].values() for record in task["records"]]
    assert len(entries) == len({record["episode"] for record in entries})
    assert Counter(record["split"] for record in entries) == {"train": 308, "validation": 71}
    for task in original["tasks"].values():
        url = task["url"].lower()
        assert "libero_10" in url and "libero-plus" not in url
    files = (Path(__file__), HERE / "closed_contact_support.md", HERE / "CLOSED_CONTACT_CPU.sbatch",
             Path(carry_check.__file__), GRASP / "labels.py", GRASP / "plan.json", GRASP / "verified.json",
             ALIGN / "v149_background_contact_replay/replay.py")
    write(LOCK, dict(sources={str(path): sha(path) for path in files}, original_plan=original["identity_sha256"],
                     episode_counts={"train": 308, "validation": 71}, plus_training_inputs=0,
                     minimum_closed_actions=MIN_CLOSE, sample_every=CHUNK))
    print("Frozen original clean contact inventory", sha(LOCK), flush=True)


def checked():
    plan = read(LOCK)
    assert plan["plus_training_inputs"] == 0
    assert all(sha(Path(path)) == digest for path, digest in plan["sources"].items())
    return plan


def closure_samples(actions, events):
    expected = carry_check.schedule(actions, events)
    closed = np.asarray(actions) > 0
    edges = np.flatnonzero(np.diff(np.r_[False, closed, False]))
    samples = []
    event_times = [(r["contact_step"], r["motion_step"], r["target"]) for r in events]
    for start, stop in zip(edges[::2], edges[1::2], strict=True):
        targets = {role for first, move, role in event_times if start <= first <= move < stop}
        if len(targets) != 1:
            continue
        role, = targets
        first_grid = ((start + MIN_CLOSE + CHUNK - 1) // CHUNK) * CHUNK
        for tick in range(first_grid, int(stop), CHUNK):
            stage = "carry" if tick in expected else "approach"
            assert tick not in expected or expected[tick] == role
            samples.append((tick, role, stage))
    assert {tick for tick, _, stage in samples if stage == "carry"} == set(expected)
    return samples


def episode(env, record, group, spec, event):
    from robosuite.utils.transform_utils import quat2axisangle
    from v149_background_contact_replay.replay import Trace, touching
    from v318_original_grasp_events import labels

    xml = group.attrs["model_file"]
    if isinstance(xml, bytes):
        xml = xml.decode()
    env.reset_from_xml_string(labels.probe.relocated(xml, (labels.probe.mine.VENDOR / "libero/libero").resolve()))
    poses = np.c_[group["obs/ee_states"][:], group["obs/gripper_states"][:]]
    raw_actions = group["actions"][:]
    states = group["states"]
    assert len(states) == len(poses) == len(raw_actions) == event["total_frames"] + 1
    source = ROOT / record["source_input"]
    assert sha(source) == record["source_input_sha256"]
    with np.load(source, allow_pickle=False) as saved:
        np.testing.assert_array_equal(raw_actions[saved["raw_frames"]], saved["expert_actions"])
    actions = raw_actions[1:]
    samples = closure_samples(actions[:, 6], event["labels"])
    if not samples:
        return {"samples": [], "unmatched": 0}
    trace = Trace(env)
    targets = dict(zip(trace.names, trace.targets, strict=True))
    observations = {}
    frames = sorted({frame for tick, _, _ in samples for frame in range(tick - 7, tick + 1)})
    for frame in frames:
        obs = env.set_init_state(states[frame + 1])
        measured = np.r_[obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"].copy()),
                         obs["robot0_gripper_qpos"]]
        if not labels.qualified(measured, poses[frame], spec["limits"]):
            continue
        data = env.sim.data
        pairs = [(data.contact[i].geom1, data.contact[i].geom2) for i in range(data.ncon)]
        observations[frame] = {
            role: val for role, val in zip(targets, touching(pairs, *trace.finger_geoms, targets.values()), strict=True)}
    result = []
    for tick, role, stage in samples:
        times = range(tick - 7, tick + 1)
        if not all(time in observations for time in times):
            continue
        window = [observations[time][role] == 3 for time in times]
        status = "held" if all(window[-3:]) else ("uncertain" if any(window) else "unheld")
        opening = float(abs(poses[tick, 6] - poses[tick, 7]))
        result.append(dict(tick=tick, role=role, stage=stage, status=status, aperture_m=opening, bilateral=window))
    return dict(samples=result, unmatched=len(samples) - len(result))


def run(task):
    import h5py
    from simulator_logging import prepare_simulator_logging
    from v318_original_grasp_events import labels
    from ..background_carry_correction.early_visual import RetryRangeFile

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    plan = checked()
    original = labels.checked()
    assert original["identity_sha256"] == plan["original_plan"]
    spec = original["tasks"][str(task)]
    proof, = GRASP.glob(f"CPU_*_t{task}/completed.json")
    assert sha(proof) == read(GRASP / "verified.json")["sources"][str(proof)]
    events = {r["episode"]: r for r in read(proof)["rows"]}
    dest = HERE / f"closed_contact_CPU_{os.environ['SLURM_JOB_ID']}_t{task}"
    dest.mkdir()
    os.environ["LIBERO_CONFIG_PATH"] = str(ROOT / "phase1/configs/libero")
    sys.path.insert(0, str(labels.probe.mine.VENDOR))
    prepare_simulator_logging(dest)
    from libero.libero.envs.env_wrapper import ControlEnv

    env = ControlEnv(spec["bddl"], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    env.seed(0)
    env.reset()
    rows = []
    try:
        with RetryRangeFile(spec["url"], byte_limit=256 * 1024**2) as connection, h5py.File(connection, "r") as data:
            for record in spec["records"]:
                event = events[record["episode"]]
                assert event["raw_demo"] == record["raw_demo"] and event["split"] == record["split"]
                samples = episode(env, record, data["data"][record["raw_demo"]], spec, event)
                row = dict(episode=record["episode"], raw_demo=record["raw_demo"], split=record["split"], **samples)
                rows.append(row)
                print("ORIGINAL_CLOSED_CONTACT", task, row["episode"], len(row["samples"]), row["unmatched"], flush=True)
            downloaded = connection.downloaded
    finally:
        env.close()
    write(dest / "verified.json", dict(lock=sha(LOCK), source=sha(proof), task=task, rows=rows,
                                        fetched_bytes=downloaded, plus_training_inputs=0, model_updates=0))


def report():
    plan = checked()
    metrics, files = {}, {}
    for task in range(10):
        path, = HERE.glob(f"closed_contact_CPU_*_t{task}/verified.json")
        part = read(path)
        assert part["lock"] == sha(LOCK) and part["task"] == task and part["plus_training_inputs"] == 0
        files[str(path)] = sha(path)
        metrics[str(task)] = part["rows"]
    records = [row for task in metrics.values() for row in task]
    assert len(records) == len({r["episode"] for r in records})
    assert dict(Counter(r["split"] for r in records)) == plan["episode_counts"]
    summary = {}
    for split in plan["episode_counts"]:
        summary[split] = {}
        for stage in ("approach", "carry"):
            sample = [s for row in records if row["split"] == split for s in row["samples"] if s["stage"] == stage]
            counts = Counter(s["status"] for s in sample)
            episodes = {key: sum(any(s["stage"] == stage and s["status"] == key for s in row["samples"])
                                 for row in records if row["split"] == split)
                        for key in ("held", "unheld", "uncertain")}
            summary[split][stage] = dict(windows=dict(counts), episodes=episodes)
    train = summary["train"]["carry"]["episodes"]
    validation = summary["validation"]["carry"]["episodes"]
    eligible = train["unheld"] >= 15 and validation["unheld"] >= 5
    write(HERE / "closed_contact_support_verified.json",
          dict(lock=sha(LOCK), sources=files, summary=summary, eligible_carry_readout=eligible,
               plus_training_inputs=0, model_updates=0))
    print("Original clean closed-contact support", summary, "admit", eligible, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "run", "report"))
    parser.add_argument("task", nargs="?", type=int)
    args = parser.parse_args()
    if args.mode == "run":
        run(args.task)
    else:
        {"freeze": freeze, "report": report}[args.mode]()
