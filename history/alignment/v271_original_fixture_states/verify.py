"""Check whether original MuJoCo snapshots can repair late clean-frame registration."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v150_clean_demo_physics.range_h5 import RangeFile
from v227_clean_metric_geometry.depth import read
from v265_clean_fixture_stage import mine
from v267_clean_fixture_motion import measure as registration


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
BYTE_LIMIT = 32 * 1024**2


def freeze():
    assert not PLAN.exists()
    prior = registration.checked()
    files = [Path(__file__), BASE / "VERIFY_CPU.sbatch", registration.PLAN, Path(mine.__file__),
             BASE.parent / "v150_clean_demo_physics/range_h5.py"]
    tasks = {}
    for t in mine.TASKS:
        old = registration.REGISTRATION / f"plan_t{t:02d}.json"
        spec = read(old)["tasks"][f"t{t:02d}"]
        assert spec["official_source"].startswith("https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/resolve/f13aa24a3da8c43c7225569f28c562979fa0e35a/libero_10/")
        eligible = prior["tasks"][str(t)]
        assert not spec["unmatched"] and [r["source_input_sha256"] for r in spec["records"]] == [r["source_input_sha256"] for r in eligible["cases"]]
        cases = [r for split in ("train", "validation")
                 for r in sorted((c for c in eligible["cases"] if c["split"] == split), key=lambda x: x["episode"])[:2]]
        assert len(cases) == 4
        files.extend((old, Path(eligible["bddl"])))
        tasks[str(t)] = dict(url=spec["official_source"], bddl=eligible["bddl"], admission=eligible["admission"], cases=cases)
    p = dict(utc=now(), tasks=tasks, sources={str(f): sha(f) for f in files}, original_clean_only=True,
             official_range_limit_per_task=BYTE_LIMIT, persisted_remote_states=False,
             candidates=[0, 1], frame_stride=4, late_window="final 64 original frames", no_training=True)
    p["identity_sha256"] = digest(p)
    write(PLAN, p)
    print(p["identity_sha256"], {k: [r["episode"] for r in v["cases"]] for k, v in tasks.items()}, flush=True)


def compare(env, case, item, group):
    import pyarrow.parquet as pq
    from robosuite.utils.transform_utils import quat2axisangle
    from scipy.spatial.transform import Rotation

    source, rows = (ROOT / case[k] for k in ("source_input", "original_parquet"))
    assert sha(source) == case["source_input_sha256"] and sha(rows) == case["parquet_sha256"]
    with np.load(source, allow_pickle=False) as archived:
        frames = archived["raw_frames"]
        assert np.array_equal(group["actions"][:][frames], archived["expert_actions"])
        np.testing.assert_allclose(group["states"][0], archived["clean_raw_initial_state"], rtol=0, atol=0)
    states = group["states"][:]
    telemetry = np.stack(pq.read_table(rows, columns=["observation.state"])["observation.state"].to_pylist())
    assert len(frames) == len(telemetry) == case["clean_steps"] and states.ndim == 2 and np.isfinite(states).all()
    assert np.all(np.diff(frames) > 0) and states.shape[1:] == env.get_sim_state().shape
    place, close, joint, at, scale = mine.predicates(env)
    sequence = []
    for frame in range(0, len(telemetry), 4):
        scores = {}
        for offset in (0, 1):
            i = frames[frame] + offset
            if i >= len(states):
                continue
            obs = env.set_init_state(states[i])
            actual = np.r_[obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"].copy()), obs["robot0_gripper_qpos"]]
            observed = telemetry[frame]
            dx = float(np.linalg.norm(actual[:3]-observed[:3]))
            dr = float((Rotation.from_rotvec(actual[3:6]).inv() * Rotation.from_rotvec(observed[3:6])).magnitude())
            dg = float(np.abs(actual[6:]-observed[6:]).max())
            limits = item["admission"]
            scores[str(offset)] = dict(translation_m=dx, rotation_rad=dr, gripper_m=dg,
               qualified=dx <= limits["max_position_metres"] and dr <= limits["max_rotation_radians"] and dg <= limits["max_gripper_metres"],
               joint_gap=float(abs(env.sim.data.qpos[at]) / scale),
               placed=bool(env.env._eval_predicate(place)), closed=bool(env.env._eval_predicate(close)))
        sequence.append(dict(frame=frame, late=frame>=len(telemetry)-64, offsets=scores))
    return dict(episode=case["episode"], split=case["split"], raw_demo=case["raw_demo"], joint=joint, frames=sequence)


def run(task):
    import h5py
    from simulator_logging import prepare_simulator_logging

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and "SLURM_JOB_ID" in os.environ
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert p["original_clean_only"] and all(sha(f) == h for f, h in p["sources"].items())
    item = p["tasks"][str(task)]
    out = BASE / f"CPU_{os.environ['SLURM_JOB_ID']}_{task}"
    out.mkdir()
    os.environ["LIBERO_CONFIG_PATH"] = str(ROOT / "phase1/configs/libero")
    sys.path.insert(0, str(mine.VENDOR))
    prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv

    env = ControlEnv(item["bddl"], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    env.seed(0)
    env.reset()
    results = []
    try:
        with RangeFile(item["url"], byte_limit=BYTE_LIMIT) as remote, h5py.File(remote, "r") as archive:
            for case in item["cases"]:
                frame = compare(env, case, item, archive["data"][case["raw_demo"]])
                results.append(frame)
                print("ORIGINAL_FIXTURE_STATE", task, case["episode"], len(frame["frames"]), flush=True)
            byte_count = remote.downloaded
    finally:
        env.close()
    report = {}
    for offset in ("0", "1"):
        report[offset] = {}
        for split in ("train", "validation"):
            samples = [r["offsets"][offset] for e in results if e["split"] == split for r in e["frames"] if r["late"] and offset in r["offsets"]]
            report[offset][split] = dict(windows=len(samples), matched=sum(s["qualified"] for s in samples),
                                         placed_open=sum(s["qualified"] and s["placed"] and not s["closed"] for s in samples))
    write(out / "completed.json", dict(utc=now(), status="completed", plan=p["identity_sha256"], task=task, rows=results,
                                       official_bytes_read=byte_count, late_summary=report, new_policy_rollouts=0))
    print(task, report, byte_count, flush=True)


if __name__ == "__main__":
    a = ArgumentParser(description=__doc__)
    a.add_argument("--freeze", action="store_true")
    a.add_argument("--task", type=int, choices=mine.TASKS)
    p = a.parse_args()
    freeze() if p.freeze else run(p.task)
