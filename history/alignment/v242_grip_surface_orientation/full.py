"""Scale the qualified clean ray labels to the existing frozen feature archive."""

from argparse import ArgumentParser
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v237_grip_relative_surface import prepare as parent
from v242_grip_surface_orientation import ray_pilot, screen


BASE = screen.BASE / "full"
PLAN = BASE / "plan.json"


def freeze():
    BASE.mkdir(exist_ok=True)
    assert not PLAN.exists()
    pilot = screen.BASE / "verified_rays.json"
    slurm_done((screen.BASE / "ray_audit_submission.txt").read_text().strip())
    evidence = read(pilot)
    assert evidence["only_original_clean"] and evidence["policy_updates"] == evidence["scored_rollouts"] == 0
    assert all(sha(path) == checksum for path,checksum in evidence["sources"].items())
    assert all(row["fine"]["episodes"] == row["all"]["episodes"] for row in evidence["splits"].values())
    signed_pilot = read(ray_pilot.PLAN)
    source = parent.BASE / "verified_readout.json"
    archive = read(source)
    assert archive["original_clean_only"] and all(sha(path) == h for path,h in archive["sources"].items())
    actor = read(parent.PLAN)
    selected = {str(t): {} for t in range(10)}
    for split, rows in actor["rows"].items():
        for sample in rows:
            w = sample["window"]
            assert w["split"] == split
            selected[str(w["task_index"])].setdefault(str(w["episode_index"]), []).append(sample)
    files = (Path(__file__), screen.BASE/"FULL_CPU.sbatch", screen.BASE/"FULL_AUDIT_CPU.sbatch", pilot, source)
    plan = dict(utc=now(), only_original_clean=True, selected=selected, parent_pilot=signed_pilot["identity_sha256"],
                coverage_original=actor["coverage"], depth_agreement_m=signed_pilot["depth_agreement_m"],
                ray_offsets=signed_pilot["ray_offsets"], held_min_episodes=screen.MIN_HELD_EPISODES,
                sources={**signed_pilot["sources"], **archive["sources"], **{str(f): sha(f) for f in files}})
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)
    print("frozen full clean orientation", actor["coverage"], plan["identity_sha256"], flush=True)


def audit(array):
    assert not (BASE / "verified.json").exists()
    plan = read(PLAN)
    assert plan["identity_sha256"] == digest({k: v for k,v in plan.items() if k != "identity_sha256"})
    assert all(sha(p) == h for p,h in plan["sources"].items()) and plan["only_original_clean"]
    records = subprocess.check_output(
        ["sacct", "-X", "-j", array, "-n", "-P", "-o", "JobID,JobIDRaw,State,ExitCode"], text=True,
    ).splitlines()
    rows, receipts, tasks = {}, {}, set()
    for row in records:
        key, raw, state, code = row.split("|")
        assert key.startswith(array + "_") and (state, code) == ("COMPLETED", "0:0")
        task = int(key.split("_", 1)[1])
        assert task not in tasks
        tasks.add(task)
        file = BASE / f"RAY_{raw}_t{task:02d}/completed.json"
        result = read(file)
        assert result["plan"] == plan["identity_sha256"] and result["task"] == task
        assert result["original_clean_only"] and result["policy_updates"] == result["scored_rollouts"] == 0
        for item in result["rows"]:
            tile = item["episode"], item["frame"], item["tile"]
            assert tile not in rows and item["task"] == task
            rows[tile] = item
        receipts[str(file)] = sha(file)
    assert tasks == set(range(10))
    reader = read(parent.BASE / "verified_readout.json")
    actor = read(parent.PLAN)
    sets, total = {}, 0
    for split in screen.SPLITS:
        source, = (Path(p) for p in reader["sources"] if Path(p).name == f"{split}.npz")
        assert sha(source) == reader["sources"][str(source)]
        with np.load(source, allow_pickle=False) as data:
            archive = {k: data[k] for k in data.files}
        expected = [(sample["window"], item) for sample in actor["rows"][split] for item in sample["tiles"]]
        want = screen.build(expected, archive)
        total += len(want)
        accepted = {}
        for tile, (index, _) in want.items():
            item = rows[tile]
            assert item["split"] == split
            if item["rejection"] is None:
                normal = np.asarray(item["tool_normal"])
                np.testing.assert_allclose(np.linalg.norm(normal), 1., atol=2e-5)
                assert item["camera_z_error_m"] <= plan["depth_agreement_m"]
                accepted[index] = normal
            else:
                assert "tool_normal" not in item
        sets[split] = screen.data_subset(archive, accepted)
    assert len(rows) == total
    train, valid = (sets[split] for split in screen.SPLITS)
    assert not set(train["episodes"]) & set(valid["episodes"])
    coverage = {k: dict(tiles=len(v["normal"]), episodes=len(set(v["episodes"])), tasks=sorted(set(v["task"].tolist())))
                for k,v in sets.items()}
    enough = all(row["episodes"] >= plan["held_min_episodes"] for row in coverage.values())
    scores = screen.metrics(train, valid) if enough else None
    supported = enough and all(scores["paired_vs"][k]["episode_95_deg"][1] < 0
                               for k in ("geometry", "shifted_visual"))
    write(BASE / "verified.json", dict(status="completed", plan=plan["identity_sha256"], array=array,
          only_original_clean=True, coverage=coverage, metrics=scores, supported=bool(supported),
          sources=receipts, scored_rollouts=0, policy_updates=0, shared_writes=0))
    print(coverage, scores, supported, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "replay", "audit"))
    cli.add_argument("value", nargs="?")
    args = cli.parse_args()
    if args.mode == "freeze":
        freeze()
    elif args.mode == "audit":
        audit(args.value)
    else:
        with patch.multiple(ray_pilot, BASE=BASE, PLAN=PLAN):
            ray_pilot.replay(int(args.value))
