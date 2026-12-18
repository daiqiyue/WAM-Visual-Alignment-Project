"""Label placed-but-open fixtures using original expert trajectories and LIBERO predicates."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v201_clean_foreground_support import masks
from v212_clean_bilateral_grasp_targets import labels
from v227_clean_metric_geometry.depth import read


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
VENDOR = ROOT / "phase1/vendor/LIBERO"
TASKS = (2, 8)
PARTS = 4
OFFSETS = (4, 12, 20)


def select(samples, valid):
    """Keep matched windows on either side of the last stable placement."""
    placed = np.array([s[0] for s in samples], dtype=bool)
    closed = np.array([s[1] for s in samples], dtype=bool)
    # Pick the start of the final contiguous placement before termination.
    if not placed[-1] or placed.all():
        return None, []
    boundary = int(np.flatnonzero(~placed)[-1]) + 1
    windows = []
    for offset in OFFSETS:
        before, after = boundary-1-offset, boundary+offset
        if not 8 <= before < boundary <= after < len(closed):
            continue
        if not valid[before-8] or not valid[before] or not valid[after-8] or not valid[after] or closed[after] or placed[before]:
            continue
        for frame in (before, after):
            on, shut, aperture = samples[frame]
            windows.append(dict(frame=frame, lead_offset=offset, placed=on, closed=shut, aperture=aperture,
                                fixture_pending=bool(on and not shut)))
    return boundary, windows


def freeze():
    assert not PLAN.exists()
    samples = [(i >= 25, i >= 47, .5) for i in range(50)]
    boundary, rows = select(samples, np.ones(50, dtype=bool))
    assert boundary == 25 and [r["frame"] for r in rows] == [20, 29, 12, 37]
    source = masks.checked()
    splits = {r["episode_index"]: (r["task_index"], r["split"]) for r in read(ROOT / "dataset_split_v3.json")["episodes"]}
    files = [Path(__file__), Path(labels.__file__), masks.PLAN, ROOT / "dataset_split_v3.json",
             BASE / "REPLAY_CPU.sbatch", BASE / "AUDIT_CPU.sbatch", BASE / "readout.py",
             BASE / "READOUT_GPU.sbatch", BASE / "READOUT_CPU.sbatch", ROOT / "alignment/v259_gallery_attention/plan.json"]
    selections = {}
    for task in TASKS:
        spec = source["tasks"][task]
        assert spec["task"] == task
        cases = [c["replay"] for c in spec["cases"]]
        assert all(splits[c["episode"]] == (task, c["split"]) for c in cases)
        bddl = VENDOR / "libero/libero/bddl_files/libero_10" / f"{spec['bddl']}.bddl"
        files.append(bddl)
        selections[str(task)] = dict(bddl=str(bddl), settings=spec["settings"], admission=spec["admission"], cases=cases,
                                     episode_counts=dict(Counter(c["split"] for c in cases)))
    p = dict(utc=now(), clean_original_demonstrations_only=True, no_rgb_from_replay=True, tasks=selections, parts_per_task=PARTS,
             offsets=OFFSETS, label="official object In and fixture Close predicates at current state, plus normalized joint gap",
             samples="paired current windows around final stable placement, opened fixture at later window, matched proprio in both windows and their causal histories",
             sources={str(f): sha(f) for f in files})
    p["identity_sha256"] = digest(p)
    write(PLAN, p)
    print(p["identity_sha256"], {k: v["episode_counts"] for k, v in selections.items()}, flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert p["clean_original_demonstrations_only"] and p["no_rgb_from_replay"]
    assert all(sha(f) == h for f, h in p["sources"].items())
    return p


def predicates(env):
    domain = env.env
    place, = (g for g in domain.parsed_problem["goal_state"] if g[0].lower() == "in")
    close, = (g for g in domain.parsed_problem["goal_state"] if g[0].lower() == "close")
    assert len(domain.parsed_problem["goal_state"]) == 2 and place[1] in domain.objects_dict
    name = close[1]
    site = domain.object_sites_dict.get(name)
    model = env.sim.model
    names = site.joints if site is not None else domain.get_object(name).joints
    hinges = [j for j in names if int(model.jnt_type[model.joint_name2id(j)]) in (2, 3)]
    joint, = hinges
    address = model.get_joint_qpos_addr(joint)
    limit = model.jnt_range[model.joint_name2id(joint)]
    assert np.isfinite(limit).all() and limit[1] > limit[0]
    return place, close, joint, address, float(limit[1]-limit[0])


def run(index):
    from simulator_logging import prepare_simulator_logging

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and "SLURM_JOB_ID" in os.environ
    p = checked()
    task = TASKS[index//PARTS]
    spec = p["tasks"][str(task)]
    out = BASE / f"CPU_{os.environ['SLURM_JOB_ID']}_{index}"
    out.mkdir()
    os.environ["LIBERO_CONFIG_PATH"] = str(ROOT / "phase1/configs/libero")
    sys.path.insert(0, str(VENDOR))
    prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv

    env = ControlEnv(spec["bddl"], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    env.seed(spec["settings"]["seed"])
    rows = []
    try:
        place, close, joint, address, span = predicates(env)
        for case in spec["cases"][index%PARTS::PARTS]:
            records = []

            def fixture_sample(env, trace):
                angle = float(env.sim.data.qpos[address])
                flags = [bool(env.env._eval_predicate(g)) for g in (place, close)]
                records.append([*flags, abs(angle)/span])
                return np.full((len(trace.names), 2, 3), np.nan)

            with patch.object(labels, "side_points", fixture_sample):
                output = labels.original_run(env, case, spec["settings"], spec["admission"])
            assert len(records) == case["clean_steps"] and np.isfinite([r[2] for r in records]).all()
            endpoint = bool(output["completed"])
            boundary, windows = select(records, output["pose"]) if endpoint else (None, [])
            rows.append(dict(episode=case["episode"], split=case["split"], task=task, endpoint_verified=endpoint,
                             placement_frame=boundary, windows=windows))
            print("CLEAN_FIXTURE_LABELS", task, case["episode"], endpoint, len(windows), flush=True)
    finally:
        env.close()
    write(out / "completed.json", dict(utc=now(), plan=p["identity_sha256"], index=index, rows=rows,
                                       fixture=close, placement=place, joint=joint, original_only=True, new_policy_rollouts=0))


def audit(array):
    p = checked()
    output = BASE / "verified_labels.json"
    assert not output.exists()
    table = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", array, "-o", "JobID,JobIDRaw,State,ExitCode"], text=True)
    jobs = {name: (raw, state, exit_code) for name, raw, state, exit_code in (line.split("|") for line in table.splitlines() if line)}
    rows = []
    signed = {}
    for i in range(PARTS*len(TASKS)):
        job, state, code = jobs[f"{array}_{i}"]
        assert (state, code) == ("COMPLETED", "0:0")
        pth = BASE / f"CPU_{job}_{i}" / "completed.json"
        signed[str(pth)] = sha(pth)
        d = read(pth)
        assert d["index"] == i and d["plan"] == p["identity_sha256"] and d["original_only"] and d["new_policy_rollouts"] == 0
        settings = p["tasks"][str(TASKS[i//PARTS])]
        assert [r["episode"] for r in d["rows"]] == [r["episode"] for r in settings["cases"][i%PARTS::PARTS]]
        for ep in d["rows"]:
            for first, later in zip(ep["windows"][::2], ep["windows"][1::2], strict=True):
                assert ep["endpoint_verified"] and not first["fixture_pending"] and later["fixture_pending"]
                assert first["lead_offset"] == later["lead_offset"] and first["frame"] < ep["placement_frame"] <= later["frame"]
            rows.append(ep)
    assert len(rows) == len({r["episode"] for r in rows})
    coverage = {}
    for split in ("train", "validation"):
        coverage[split] = {}
        for task in TASKS:
            chosen = [r for r in rows if r["split"] == split and r["task"] == task]
            coverage[split][str(task)] = dict(replayed=len(chosen), outcomes_verified=sum(r["endpoint_verified"] for r in chosen),
                                             episodes_with_pairs=sum(bool(r["windows"]) for r in chosen), windows=sum(len(r["windows"]) for r in chosen))
    write(output, dict(utc=now(), status="completed", plan=p["identity_sha256"], scopes=coverage,
                       sources=signed, rows=rows, original_only=True, new_rgb_from_replay=0))
    print(coverage, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "audit"))
    parser.add_argument("key", nargs="?")
    a = parser.parse_args()
    if a.stage == "freeze":
        freeze()
    elif a.stage == "run":
        run(int(a.key))
    else:
        audit(a.key)
