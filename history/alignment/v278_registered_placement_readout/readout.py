"""Probe verified object placement targets in the original native action views."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v128_clean_motion_prior.retrieval import read_episode
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v259_gallery_attention import probe as source
from v275_clean_placement_displacement import labels as placement
from v276_expert_release_waypoint import readout as waypoint


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
TARGETS = BASE / "clean_targets.json"
LEADS = tuple(lo for lo, _ in placement.LEADS)


def prepare(audit_job):
    from v6.data import Windows

    slurm_done(audit_job)
    p, _ = placement.checked()
    registration = read(placement.RESULT)
    assert registration["plan"] == p["identity_sha256"] and registration["original_clean_only"]
    assert all(sha(f) == h for f, h in registration["sources"].items())
    apis = {split: Windows(split) for split in ("train", "validation")}
    specs = {e["episode_index"]: e for api in apis.values() for e in api.episodes}
    checkpoint = source.checked()
    files = (Path(__file__), Path(waypoint.__file__), placement.PLAN, placement.RESULT, source.PLAN,
             BASE / "PREPARE_CPU.sbatch", BASE / "PROBE_GPU.sbatch", BASE / "AUDIT_CPU.sbatch",
             BASE / "DISPATCH_CPU.sbatch", BASE / "dispatch.py", ROOT / "dataset_split_v3.json")
    plan = dict(utc=now(), raw_clean_only=True, teacher_only_target=True, source_checkpoint=checkpoint["source_checkpoint"],
                checkpoint_plan=checkpoint["checkpoint_plan"], leads=LEADS, penalty=waypoint.PENALTY, arms=waypoint.ARMS,
                target="from current held object position to registered stable placement in current gripper frame",
                query="same current original images, past/current proprio and elapsed count as v276",
                labels_verified_job=audit_job, multi_object_windows="exclude any simultaneous ambiguous current windows",
                decision="matched probe improves over proprio and own spatially shuffled control; >=20 heldout episodes across >=4 tasks",
                source_sha256={str(f):sha(f) for f in files})
    plan["identity_sha256"] = digest(plan)
    rows, ambiguous = [], []
    for rec in registration["records"]:
        if not rec["candidates"]:
            continue
        n, split, task = (rec[k] for k in ("episode", "split", "task"))
        episode = specs[n]
        assert (episode["split"], episode["task_index"]) == (split,task)
        states, _ = read_episode(apis[split], episode)
        multiplicity = Counter(r["frame"] for r in rec["candidates"])
        for item in rec["candidates"]:
            frame = item["frame"]
            if multiplicity[frame] != 1:
                ambiguous.append(dict(episode=n, frame=frame, object=item["object"]))
                continue
            if frame < 8:
                continue
            w = waypoint.example(n, task, split, frame, item["settled_frame"], states)
            # Rotate world displacement into the current observed gripper orientation.
            landing = np.r_[states[frame,:3].astype(np.float64) + item["displacement_world_m"], np.zeros(5)]
            w["target_m"] = waypoint.target(states[frame], landing).tolist()
            w["actual_lead"] = w["lead"]
            w["lead"] = item["lead"][0]
            w["object_label_only"] = item["object"]
            np.testing.assert_allclose(np.linalg.norm(w["target_m"]),np.linalg.norm(item["displacement_world_m"]),atol=1e-10)
            rows.append(w)
    coverage = {}
    for split in apis:
        active = [r["window"] for r in rows if r["window"]["split"] == split]
        coverage[split] = dict(windows=len(active), episodes=len({r["episode_index"] for r in active}),
                               tasks=dict(Counter(r["task_index"] for r in active)))
    held = coverage["validation"]
    assert not PLAN.exists()
    write(PLAN, plan)
    write(TARGETS, dict(utc=now(), status="completed", plan=plan["identity_sha256"], rows=rows, coverage=coverage,
                        original_clean_only=True, simultaneous_ambiguous=ambiguous,
                        eligible=held["episodes"] >= 20 and len(held["tasks"]) >= 4 and coverage["train"]["episodes"] >= 40,
                        physical_registration=sha(placement.RESULT)))
    print(coverage, flush=True)


def execute(stage, job):
    targets = read(TARGETS)
    if not targets["eligible"]:
        if stage == "extract":
            write(BASE/"not_run.json",dict(utc=now(),reason="prelocked independent clean coverage",coverage=targets["coverage"],
                                           new_policy_rollouts=0))
            print("Insufficient independent clean coverage",targets["coverage"],flush=True)
        else:
            assert (BASE/"not_run.json").exists()
        return
    with patch.multiple(waypoint, BASE=BASE, PLAN=PLAN, LABELS=TARGETS, LEADS=LEADS):
        if stage == "extract":
            waypoint.extract()
        else:
            waypoint.audit(job)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "extract", "audit"))
    cli.add_argument("job", nargs="?")
    args = cli.parse_args()
    if args.stage == "prepare":
        prepare(args.job)
    else:
        execute(args.stage,args.job)
