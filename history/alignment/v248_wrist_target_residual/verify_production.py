"""Independently verify actual policy updates and fixed clean validation points."""

from argparse import ArgumentParser
from collections import defaultdict

import numpy as np

from v33.common import now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v216_contact_direct.live_readback import json_lines
from v227_clean_metric_geometry.depth import read
from v232_wrist_height_policy.verify_intermediate import compare
from v237_grip_relative_surface.verify_training import NATIVE, action
from . import production


def verify(limit):
    p = production.checked()
    submit = read(production.OUT / "submission.json")
    assert submit["identity_sha256"] == p["identity_sha256"]
    out = production.OUT / f"GPU_{submit['training_job']}"
    calibration = read(out / "calibration.json")
    assert calibration["original_clean_train_only"] and calibration["estimated_on_actual_10k_anchor"]
    assert [r["window"] for r in calibration["examples"]] == [p["training_labels"][i]["window"] for i in p["calibration"]]
    ratio = np.array([r["ratio"] for r in calibration["examples"]])
    weight = calibration["coefficient"]
    assert (ratio > 0).all() and np.isfinite(ratio).all() and np.median(ratio*weight) <= .100001
    assert np.quantile(ratio*weight,.95) <= .300001
    start_path = out / "validation_10000.json"
    start = read(start_path)
    assert start["action_windows"] == read(NATIVE/"initial.json")["action_windows"]
    log = out/"updates.jsonl"
    updates = json_lines(log)[:limit]
    assert len(updates) == limit and 4 <= limit <= 5000
    comparator = json_lines(NATIVE/"updates.jsonl")[:3]
    assert all(all(row[k] == ref[k] for k in ("step","key","action","video"))
               for row, ref in zip(updates[:3],comparator,strict=True))
    for row, spec in zip(updates, p["schedule"]):
        assert (row["step"],row["key"]) == (spec["index"]+1,spec["key"])
        assert np.isfinite([row["action"],row["clip"]]).all()
        if spec["wrist"] is None:
            assert row["depth"] is None and row["weighted_depth_gradient"] is None
        else:
            assert np.isfinite(row["depth"]) and row["weighted_depth_gradient"] > 0
    assert updates[3]["direct_wrist_tiles"] == 196
    milestones = {}
    sources = [production.PLAN, start_path, out/"calibration.json"]
    for point in (10750,12500,15000):
        path = out/f"validation_{point}.json"
        if point > 10000+limit or not path.exists():
            continue
        sources.append(path)
        v = read(path)
        by_episode = defaultdict(list)
        for before, after in zip(start["wrist_localization"],v["wrist_localization"],strict=True):
            assert before["window"] == after["window"] and before["window"]["split"] == "validation"
            by_episode[before["window"]["episode_index"]].append((before["error_px"],after["error_px"]))
        assert len(by_episode) == 24
        spatial = compare((ep,a,b) for ep, rows in by_episode.items() for a,b in rows)
        result = dict(actions_compared_to_anchor=action(start,v), wrist_px=spatial)
        matched = NATIVE / f"validation_{point}.json"
        if matched.exists():
            sources.append(matched)
            result["actions_compared_to_matched_native"] = action(read(matched),v)
        milestones[point] = result
    if limit == 5000:
        slurm_done(submit["training_job"])
        path = out / "completed.json"
        done = read(path)
        assert done["point"]["full_restore_exact"] and done["new_updates"] == 5000 and done["coverage"]["unique_episodes"] == 308
        assert done["updates_sha256"] == sha(log) and done["point"]["validation_sha256"] == sha(out/"validation_15000.json")
        sources.append(path)
    else:
        assert updates[-1]["step"] == 10000+limit
    result = production.OUT / f"verified_{10000+limit}.json"
    assert not result.exists()
    write(result,dict(utc=now(), job=submit["training_job"], plan=p["identity_sha256"], verified_updates=limit,
                      auxiliary_updates=sum(row["depth"] is not None for row in updates),
                      first_auxiliary=updates[3], coefficient=weight, milestones=milestones,
                      initial_wrist_error_px=start["wrist_localization_error_px"],
                      matched_initial_action_windows=len(start["action_windows"]),
                      original_clean_only=True, sources={str(path):sha(path) for path in sources}))
    print(result, updates[3], flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("updates",type=int)
    verify(cli.parse_args().updates)
