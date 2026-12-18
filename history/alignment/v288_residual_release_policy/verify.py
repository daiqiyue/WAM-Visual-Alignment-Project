"""Independently verify each matched native residual-policy milestone."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from v33.common import now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v229_wrist_depth_policy import prepare as matched
from v232_wrist_height_policy.verify_intermediate import compare
from v282_placement_policy.verify import paired_action, rows
from v287_release_visual_residual import probe

from . import production


def compare_cohorts(reference, candidate, labels):
    by_cohort = {"standard": [], "terminal": []}
    for a,b,label in zip(reference["placement"],candidate["placement"],labels,strict=True):
        assert a["window"] == b["window"] == label["window"] and a["target"] == b["target"]
        assert a["window"]["split"] == "validation"
        by_cohort[label["cohort"]].append((a["window"]["episode_index"],a["error_mm"],b["error_mm"]))
    assert [len(x) for x in by_cohort.values()] == [103,53]
    stats = {k:compare(y) for k,y in by_cohort.items()}
    assert [v["episodes"] for v in stats.values()] == [53,29]
    return stats


def checkpoint(path):
    p = read(path)
    assert p["exact_training_resume_available"] and Path(p["path"]).stat().st_size == p["bytes"]
    assert sha(p["path"]) == p["sha256"]


def verify(count):
    plan = production.checked()
    launch_path = production.OUT / "submission.json"
    launch = read(launch_path)
    assert launch["identity_sha256"] == plan["identity_sha256"]
    job = launch["training_job"]
    folder = production.OUT / f"GPU_{job}"
    early, calibration, trace = (folder / f for f in ("validation_10000.json","calibration.json","updates.jsonl"))
    start, weight = read(early), read(calibration)
    assert start["action_windows"] == read(matched.NATIVE/"initial.json")["action_windows"]
    measured = compare_cohorts(start,start,plan["held_labels"])
    offline = read(probe.BASE / "verified.json")["results"]
    for cohort,item in measured.items():
        assert abs(item["initial"]-offline[cohort]["mae_mm"]["cross_fitted_native"]) < .0001
    assert weight["examples"] == plan["gradient_qualification"] and weight["original_clean_train_only"]
    ratios = [r["gradient"]["depth_norm"]/r["gradient"]["native_norm"] for r in weight["examples"]]
    assert len(ratios) == 18 and all(r["future_gradient_zero"] for r in weight["examples"])
    median,p95 = np.quantile(ratios,(.5,.95))
    assert weight["coefficient"] == plan["auxiliary_weight"] and np.isclose(weight["coefficient"],min(1.,.05/median,.20/p95),rtol=1e-12)
    trace_hash, actual = rows(trace,count)
    _, native = rows(matched.NATIVE/"updates.jsonl",3)
    assert all(all(a[k]==b[k] for k in ("step","key","action","video")) for a,b in zip(actual[:3],native,strict=True))
    assert actual[3]["direct_wrist_tiles"] == 392
    coverage = set()
    for a,b in zip(actual,plan["schedule"]):
        assert (a["step"],a["key"]) == (b["index"]+1,b["key"])
        i = b["wrist"]
        if i is None:
            assert a["depth"] is None and a["weighted_depth_gradient"] is None
        else:
            assert np.isfinite(a["depth"]) and a["weighted_depth_gradient"] > 0
            coverage.add(i)
    source = [Path(__file__),production.PLAN,launch_path,early,calibration]
    history = {}
    for step in (10750,12500,15000):
        if step > 10000+count:
            continue
        path = folder / f"validation_{step}.json"
        point = read(path)
        entry = dict(release_vs_anchor=compare_cohorts(start,point,plan["held_labels"]),
                     action_vs_anchor=paired_action(start,point))
        reference = matched.NATIVE / path.name
        if reference.exists():
            entry["action_vs_native"] = paired_action(read(reference),point)
            source.append(reference)
        history[str(step)] = entry
        source.append(path)
    if count == 2500:
        receipt = folder / "checkpoint_12500_receipt.json"
        checkpoint(receipt)
        source.append(receipt)
    if count == 5000:
        slurm_done(job)
        end = folder / "completed.json"
        result = read(end)
        assert result["plan"] == plan["identity_sha256"] and result["no_teacher_in_policy"] and result["shared_writes"] == 0
        assert result["coverage"]["unique_episodes"] == 308 and result["point"]["full_restore_exact"]
        assert result["updates_sha256"] == sha(trace) == trace_hash and result["new_updates"] == count
        assert result["point"]["validation_sha256"] == sha(result["point"]["validation"])
        receipt = result["point"]["receipt"]
        assert receipt["exact_training_resume_available"] and sha(receipt["path"]) == receipt["sha256"]
        assert len(coverage) == 725 and sum(a["depth"] is not None for a in actual) == 1250
        source.append(end)
    destination = production.OUT / f"verified_{10000+count}.json"
    assert not destination.exists()
    write(destination,dict(utc=now(),job=job,plan=plan["identity_sha256"],step=10000+count,actual_updates=count,
          auxiliary_updates=sum(a["depth"] is not None for a in actual),auxiliary_windows=len(coverage),
          initial_readout=measured,matched_initial_actions=142,first_auxiliary=actual[3],first_three_match=True,
          source_log_prefix_sha256=trace_hash,validation=history,original_clean_only=True,runs_completed=count==5000,
          sources={str(f):sha(f) for f in source}))
    print(destination,flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("updates",type=int,choices=(4,750,2500,5000))
    verify(cli.parse_args().updates)
