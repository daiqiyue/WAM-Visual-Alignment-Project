"""Audit each fixed archive replay and report definite, excluded, and uncertain approaches."""

from pathlib import Path
import subprocess
import sys

import numpy as np

from v33.common import now, sha, write
from v227_clean_metric_geometry.depth import read
from v243_target_approach.replay import BASE, PLAN


def score(rows, cutoffs):
    out = {}
    for name in ("any_pad_min_interval_m", "both_pads_min_interval_m"):
        intervals = np.asarray([row[name] for row in rows])
        out[name] = {str(round(threshold*1000)): dict(near=int((intervals[:,1] <= threshold).sum()),
                      farther=int((intervals[:,0] > threshold).sum()),
                      unresolved=int(((intervals[:,0] <= threshold) & (intervals[:,1] > threshold)).sum()))
                     for threshold in cutoffs}
        out[name]["median_bounds_mm"] = (1000*np.median(intervals,axis=0)).tolist()
    return dict(cases=len(rows), target_touched=sum(row["old_contact_step"] is not None for row in rows), bounds=out)


def run(array):
    p = read(PLAN)
    cases = p["cases"]
    assert all(sha(path) == h for path,h in p["sources"].items())
    jobs = subprocess.check_output(["sacct","-X","-j",array,"-n","-P","-o","JobID,JobIDRaw,State,ExitCode"],text=True)
    rows, sources, tasks = {}, {str(PLAN):sha(PLAN),str(Path(__file__)):sha(__file__)}, set()
    for row in jobs.splitlines():
        key, raw, state, code = row.split("|")
        assert key.startswith(array+"_") and (state,code) == ("COMPLETED","0:0")
        task = int(key.split("_",1)[1])
        assert task not in tasks
        tasks.add(task)
        source = BASE/f"CPU_{raw}_t{task:02d}/completed.json"
        child = read(source)
        assert child["plan"] == p["identity_sha256"] and child["task"] == task and not child["pilot"]
        assert not child["policy_inference"] and child["scored_rollouts"] == child["shared_writes"] == 0
        assert len(child["rows"]) == 6
        for case, result in child["rows"].items():
            assert case not in rows and cases[case]["case"]["task_index"] == task
            assert result["samples"] == cases[case]["steps"] + 1
            assert result["start_state_max_abs"] <= 1e-10 and result["positions_max_abs_m"] < 1e-8
            for field in ("any_pad_min_interval_m","both_pads_min_interval_m"):
                lo,hi = result[field]
                assert np.isfinite([lo,hi]).all() and 0 <= lo <= hi
            rows[case] = result
        sources[str(source)] = sha(source)
    assert tasks == set(range(10)) and set(rows) == set(cases) and len(rows) == 60
    groups = {}
    for name, select in (
        ("clean",lambda r:r["case"]["suite"] == "clean"),
        ("background_success",lambda r:r["case"]["suite"] == "plus" and r["success"]),
        ("thirty_seven_settings_background_failure",lambda r:r["persistent_background_failure"]),
        ("persistent_no_target_touch",lambda r:r["persistent_background_failure"]),
    ):
        chosen = [rows[case] for case,rec in cases.items() if select(rec)]
        if name == "persistent_no_target_touch":
            chosen = [row for row in chosen if row["old_contact_step"] is None]
        groups[name] = score(chosen,p["distance_thresholds_m"])
    output = BASE/"verified.json"
    assert not output.exists()
    write(output,dict(utc=now(),status="completed",plan=p["identity_sha256"],
          scope="Only v184's executed actions from archived clean and exposed background development.",
          groups=groups, rows=rows, sources=sources, policy_updates=0, new_scored_rollouts=0, shared_writes=0))
    print(groups,flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
