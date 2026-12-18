"""Compare coarse and physical ray normals on the same frozen clean pilot tiles."""

from collections import Counter
from pathlib import Path
import subprocess
import sys

import numpy as np

from v33.common import digest, sha, write
from v227_clean_metric_geometry.depth import read
from v237_grip_relative_surface import prepare as parent
from v242_grip_surface_orientation import ray_pilot, screen


def counts(rows):
    return dict(tiles=len(rows), episodes=len({row["episode"] for row in rows}),
                tasks=sorted({row["task"] for row in rows}))


def summarize(rows, coarse, fine):
    def key(row):
        return row["episode"], row["frame"], row["tile"]

    uses_both = [key(row) for row in rows if key(row) in coarse and key(row) in fine]
    degrees = [float(np.rad2deg(np.arccos(np.clip(coarse[k] @ fine[k], -1, 1)))) for k in uses_both]
    return dict(all=counts(rows), fine=counts([row for row in rows if key(row) in fine]),
                coarse=counts([row for row in rows if key(row) in coarse]), both=len(degrees),
                both_angular_median=float(np.median(degrees)) if degrees else None,
                both_angular_90=float(np.quantile(degrees, .90)) if degrees else None,
                fine_rejection=dict(Counter(row["rejection"] or "accepted" for row in rows)))


def main(array):
    plan_path = ray_pilot.PLAN
    plan = read(plan_path)
    assert plan["identity_sha256"] == digest({k: v for k,v in plan.items() if k != "identity_sha256"})
    assert all(sha(p) == h for p,h in plan["sources"].items()) and plan["only_original_clean"]
    records = subprocess.check_output(
        ["sacct", "-X", "-j", array, "-n", "-P", "-o", "JobID,JobIDRaw,State,ExitCode"],
        text=True,
    ).splitlines()
    assert len(records) == len(plan["tasks"])
    rows, sources = [], {str(plan_path): sha(plan_path), str(Path(__file__)): sha(__file__)}
    for row in records:
        job_id, raw_id, state, code = row.split("|")
        assert job_id.startswith(array + "_") and (state, code) == ("COMPLETED", "0:0")
        task = int(job_id.split("_")[1])
        path = screen.BASE / f"RAY_{raw_id}_t{task:02d}/completed.json"
        receipt = read(path)
        assert receipt["plan"] == plan["identity_sha256"] and receipt["task"] == task
        assert receipt["original_clean_only"] and receipt["scored_rollouts"] == receipt["policy_updates"] == 0
        rows.extend(receipt["rows"])
        sources[str(path)] = sha(path)
    want = {}
    for task in plan["selected"].values():
        for samples in task.values():
            for sample in samples:
                w = sample["window"]
                for tile in sample["tiles"]:
                    key = w["episode_index"], w["frame"], tile["tile"]
                    assert key not in want
                    want[key] = (len(want), tile["target"])
    assert { (row["episode"], row["frame"], row["tile"]) for row in rows } == set(want)
    assert len(rows) == len(want)
    fine = {}
    for row in rows:
        if row["rejection"] is None:
            assert row["camera_z_error_m"] <= plan["depth_agreement_m"]
            n = np.asarray(row["tool_normal"])
            np.testing.assert_allclose(np.linalg.norm(n), 1., atol=2e-5)
            fine[row["episode"], row["frame"], row["tile"]] = n
        else:
            assert "tool_normal" not in row
    episodes = {e["episode_index"]: e for e in read(parent.camera.DATASET)["episodes"]}
    rigs = read(parent.camera.CALIBRATION)["camera_calibration"]
    distances, source = parent.verified_depth()
    normal = screen.targets(want, rigs, episodes, distances)
    coarse = {key: normal[i] for key, (i, _) in want.items() if i in normal}
    assert all(row["split"] == episodes[row["episode"]]["split"] for row in rows)
    splits = {split: summarize([row for row in rows if row["split"] == split], coarse, fine)
              for split in screen.SPLITS}
    output = screen.BASE / "verified_rays.json"
    assert not output.exists()
    write(output, dict(status="completed", plan=plan["identity_sha256"], array=array, only_original_clean=True,
                       splits=splits, scorer="same physical RGB-aligned wrist tiles on preselected clean demonstrations",
                       scored_rollouts=0, policy_updates=0, sources={**sources, **source}))
    print(splits, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
