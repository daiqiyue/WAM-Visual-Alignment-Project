"""Explain physical stages of every background flip in a completed paired study."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys

from v33.common import ROOT, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v224_pose_surface_prior.paired_progress import ANCHOR, IDENTITY, NATIVE, load_proofs
from v227_clean_metric_geometry.depth import read
from v243_target_approach import replay as clean
from v253_dino_wrist_action_bias.paired_prefix import state_and_command
from v258_wrist_bias_background_replay import replay as physical


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
RECORDS = {"original_10k": ANCHOR.parent, "matched_15k": NATIVE,
           "aligned_15k": BASE.parent / "v248_wrist_target_residual/development"}


def freeze():
    assert not PLAN.exists()
    final = RECORDS["aligned_15k"] / "matched_results.json"
    sources = {str(f): sha(f) for f in (Path(__file__), BASE / "REPLAY_CPU.sbatch",
               BASE / "AUDIT_CPU.sbatch", Path(physical.__file__), clean.PLAN, final)}
    paired = read(final)
    variants = {}
    for arm, directory in RECORDS.items():
        variants[arm], plan, evidence = load_proofs(directory)
        assert len(variants[arm]) == 140 and paired["protocol"] == plan["protocol"]
        sources.update(evidence)
    original = read(clean.PLAN)
    chosen = [r for r in paired["rows"] if r["category"] == "Background Textures"]
    assert len(chosen) == 40
    cases = []
    for row in chosen:
        case = row["case_id"]
        records = {k: rows[case] for k, rows in variants.items()}
        assert [r["success"] for r in records.values()] == [row["v184"], row["matched"], row["candidate"]]
        if row["candidate"] == row["matched"]:
            continue
        ref = records["original_10k"]
        canonical = original["cases"][case]
        assert canonical["success"] == ref["success"] and canonical["actions_sha256"] == ref["executed_action_array_sha256"]
        for file in (canonical["init"], canonical["bddl"], canonical["trace"]):
            assert sha(file) == original["sources"][file]
            sources[file] = original["sources"][file]
        guard = None
        for current in records.values():
            assert all(current[k] == ref[k] for k in (*IDENTITY, "perturbation"))
            folder, start, _, _, _ = state_and_command(current)
            guard = start if guard is None else guard
            assert start == guard
            for fname in ("actions.npy", "metadata.json", "canonical_start_guard.json", "initial_sim_state.npy"):
                f = folder / fname
                sources[str(f)] = sha(f)
        cases.append(dict(case=case, gain=bool(row["candidate"]), arms=records,
                          reference={k: canonical[k] for k in ("init", "bddl", "trace", "raw", "target")}))
    assert len(cases) == 4 and sum(r["gain"] for r in cases) == 2
    p = dict(utc=now(), pairs=cases, sources=sources, protocol=paired["protocol"],
             scope="all four background flips, both directions; archived actions only",
             new_policy_rollouts=0, used_for_training=False)
    p["identity_sha256"] = digest(p)
    write(PLAN, p)
    print(p["identity_sha256"], [(r["case"], r["gain"]) for r in cases], flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert all(sha(f) == h for f, h in p["sources"].items())
    assert p["new_policy_rollouts"] == 0 and not p["used_for_training"]
    return p


def run(index):
    from simulator_logging import prepare_simulator_logging

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and "SLURM_JOB_ID" in os.environ
    p = checked()
    case = p["pairs"][index]
    out = BASE / f"CPU_{os.environ['SLURM_JOB_ID']}_{index}"
    out.mkdir()
    prepare_simulator_logging(out)
    os.environ["LIBERO_CONFIG_PATH"] = str(ROOT / "phase1/configs/libero")
    sys.path.insert(0, str(clean.VENDOR))
    from libero.libero.envs.env_wrapper import ControlEnv

    spec = case["reference"]
    traces = {}
    for arm, rec in case["arms"].items():
        env = ControlEnv(spec["bddl"], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
        try:
            traces[arm] = physical.replay(env, spec, rec, read(spec["trace"]) if arm == "original_10k" else None)
        finally:
            env.close()
    d = dict(utc=now(), status="completed", plan=p["identity_sha256"], index=index,
             case=case["case"], gain=case["gain"], arms=traces, new_policy_rollouts=0)
    write(out / "completed.json", d)
    print(case["case"], {k: (v["first_bilateral_reference_contact"], v["first_goal_true"], v["final_goals"])
                         for k, v in traces.items()}, flush=True)


def audit(job):
    p = checked()
    import subprocess

    receipt = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", job, "-o",
                                       "JobID,JobIDRaw,State,ExitCode"], text=True)
    accounted = {}
    for line in receipt.strip().splitlines():
        array, rawid, status, code = line.split("|")
        assert status == "COMPLETED" and code == "0:0"
        base, idx = array.split("_")
        assert base == job
        accounted[int(idx)] = rawid
    assert set(accounted) == set(range(len(p["pairs"])))
    proof, rows = {}, []
    for i, case in enumerate(p["pairs"]):
        f = BASE / f"CPU_{accounted[i]}_{i}/completed.json"
        r = read(f)
        assert r["case"] == case["case"] and r["index"] == i and r["gain"] == case["gain"]
        assert r["plan"] == p["identity_sha256"] and r["new_policy_rollouts"] == 0
        assert r["arms"]["original_10k"]["baseline_trace_verified"]
        for arm in RECORDS:
            assert r["arms"][arm]["success"] == case["arms"][arm]["success"]
        proof[str(f)] = sha(f)
        rows.append(r)
    write(BASE / "verified.json", dict(utc=now(), status="completed", plan=p["identity_sha256"], sources=proof,
                                      rows=rows, new_policy_rollouts=0, used_for_training=False))
    print("Verified paired background flips", len(rows), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "audit"))
    cli.add_argument("arg", nargs="?")
    a = cli.parse_args()
    if a.stage == "freeze":
        freeze()
    elif a.stage == "run":
        run(int(a.arg))
    else:
        audit(a.arg)
