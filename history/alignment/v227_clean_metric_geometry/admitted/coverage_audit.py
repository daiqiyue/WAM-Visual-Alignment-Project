"""Audit view-level attrition without rerunning simulations or fitting a policy."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from v33.common import now, sha, write
from v227_clean_metric_geometry import depth
from v227_clean_metric_geometry.admitted.admitted_depth import BASE, PLAN


def run():
    plan = depth.read(PLAN)
    verified = BASE/"verified.json"
    final = depth.read(verified)
    assert final["plan"] == plan["identity_sha256"] and final["only_original_clean"]
    counts = defaultdict(Counter)
    episodes = defaultdict(lambda: dict(planned=set(),accepted=set()))
    omitted_errors = defaultdict(list)
    errors = defaultdict(list)
    for path, check in final["sources"].items():
        assert sha(path) == check
        receipt = depth.read(path)
        assert sha(receipt["npz"]) == receipt["sha256"]
        with np.load(receipt["npz"],allow_pickle=False) as a:
            tiles = a["valid_ray_fraction"] >= depth.HIT_FRACTION
        assert len(tiles) == len(receipt["rows"])
        for accepted, rows in ((True,receipt["rows"]),(False,receipt["rejected"])):
            for i, row in enumerate(rows):
                split, view = row["split"], row["view"]
                scope = (f"{split}/{view}",f"{split}/{view}/task{row['task']:02d}")
                for key in scope:
                    c = counts[key]
                    c["scheduled"] += 1
                    episodes[key]["planned"].add(row["episode"])
                    if accepted:
                        check = row["static_world_geometry_check"]
                        assert check["p95_metres"] < .003
                        c["accepted"] += 1
                        c["valid_tiles"] += int(tiles[i].sum())
                        c["views_with_valid_tiles"] += bool(tiles[i].any())
                        episodes[key]["accepted"].add(row["episode"])
                        errors[key].append(check["p95_metres"])
                    else:
                        c[row["reason"]] += 1
                        if row["reason"] == "near_geometry_ray_depth":
                            omitted_errors[key].append(row["static_world_geometry_check"]["detail"])
    out = {}
    for name, count in sorted(counts.items()):
        accepted = int(count["accepted"])
        out[name] = dict(counts=dict(count), accepted_view_fraction=accepted/count["scheduled"],
                         planned_episodes=len(episodes[name]["planned"]), accepted_episodes=len(episodes[name]["accepted"]),
                         accepted_max_p95_mm=(1000*max(errors[name]) if errors[name] else None),
                         rejected_median_p95_mm=(1000*float(np.median(omitted_errors[name])) if omitted_errors[name] else None))
    rollup = [row["counts"] for key,row in out.items() if key.count("/")==1]
    assert sum(c["scheduled"] for c in rollup) == plan["selected_views"]
    assert sum(c.get("accepted",0) for c in rollup) == final["valid_views"]
    report = BASE/"verified_coverage_by_camera_task.json"
    assert not report.exists()
    write(report,dict(utc=now(),plan=final["plan"],depth_audit_sha256=sha(verified),
                      original_clean_only=True,groups=out,policy_updates=0,scored_rollouts=0))
    for key, row in out.items():
        if key.count("/")==1:
            print(key,row,flush=True)


if __name__ == "__main__":
    run()
