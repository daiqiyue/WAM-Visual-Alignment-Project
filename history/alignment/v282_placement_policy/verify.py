"""Independently verify matched placement updates, margins and checkpoint receipts."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path

import numpy as np

from v33.common import now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v229_wrist_depth_policy import prepare as matched
from v232_wrist_height_policy.verify_intermediate import compare

from . import production


def rows(path,count):
    with path.open() as stream:
        prefix = tuple(islice(stream,count))
    assert len(prefix) == count and all(line.endswith("\n") for line in prefix)
    return sha256("".join(prefix).encode()).hexdigest(), [json.loads(line) for line in prefix]


def paired_action(reference,candidate):
    consistent = list(zip(reference["action_windows"],candidate["action_windows"],strict=True))
    assert len(consistent)==142 and all(x["key"]==y["key"] for x,y in consistent)
    return {metric: compare((int(a["key"].split(":")[0][7:]),a[metric],b[metric]) for a,b in consistent)
            for metric in ("mae","first_four")}


def paired_placement(reference,candidate):
    data = []
    for a,b in zip(reference["placement"],candidate["placement"],strict=True):
        assert a["window"]==b["window"] and a["target"]==b["target"]
        assert a["window"]["split"]=="validation"
        data.append((a["window"]["episode_index"],a["error_mm"],b["error_mm"]))
    assert len(data)==68
    result = compare(data)
    assert result["episodes"]==28
    return result


def verify(count):
    plan = production.checked()
    launch_path = production.OUT/"submission.json"
    launch = read(launch_path)
    assert launch["identity_sha256"]==plan["identity_sha256"]
    job = launch["training_job"]
    out = production.OUT/f"GPU_{job}"
    opener = out/"validation_10000.json"
    calibration = out/"calibration.json"
    trace = out/"updates.jsonl"
    start = read(opener)
    assert start["action_windows"]==read(matched.NATIVE/"initial.json")["action_windows"]
    assert len(start["action_windows"])==142 and len(start["placement"])==68
    measured = read(calibration)
    assert measured["examples"] == plan["gradient_qualification"] and measured["original_clean_train_only"]
    weight = measured["coefficient"]
    ratios = [r["gradient"]["depth_norm"]/r["gradient"]["native_norm"] for r in measured["examples"]]
    median,p95 = (np.quantile(ratios,q) for q in (.5,.95))
    assert weight==plan["auxiliary_weight"] and np.isclose(weight,min(1.,.05/median,.20/p95),rtol=1e-12)
    trace_sha,data = rows(trace,count)
    _,native_prefix = rows(matched.NATIVE/"updates.jsonl",3)
    assert all(all(a[k]==b[k] for k in ("step","key","action","video")) for a,b in zip(data[:3],native_prefix,strict=True))
    assert data[3]["direct_wrist_tiles"]==392
    touched = set()
    for i,(actual,spec) in enumerate(zip(data,plan["schedule"])):
        assert (actual["step"],actual["key"])==(spec["index"]+1,spec["key"])
        if spec["wrist"] is None:
            assert actual["depth"] is None and actual["weighted_depth_gradient"] is None
            continue
        assert actual["weighted_depth_gradient"]>0 and np.isfinite(actual["depth"])
        assert i%4==3
        touched.add(spec["wrist"])
    points = {}
    material = [Path(__file__),production.PLAN,launch_path,opener,calibration]
    for step in (10750,12500,15000):
        path = out/f"validation_{step}.json"
        if step>10000+count or not path.exists():
            continue
        current=read(path)
        record = dict(placement_vs_anchor=paired_placement(start,current),action_vs_anchor=paired_action(start,current))
        reference=matched.NATIVE/f"validation_{step}.json"
        if reference.exists():
            record["action_vs_matched"]=paired_action(read(reference),current)
            material.append(reference)
        material.append(path)
        points[str(step)] = record
    if count == 2500:
        f=out/"checkpoint_12500_receipt.json"
        cp=read(f)
        assert cp["exact_training_resume_available"] and sha(cp["path"])==cp["sha256"]
        material.append(f)
    if count == 5000:
        slurm_done(job)
        f=out/"completed.json"
        status=read(f)
        assert status["new_updates"]==5000 and status["point"]["full_restore_exact"]
        assert status["updates_sha256"]==sha(trace)==trace_sha
        assert status["coverage"]["unique_episodes"]==308 and status["no_teacher_in_policy"]
        assert status["point"]["validation_sha256"]==sha(status["point"]["validation"])
        receipt=status["point"]["receipt"]
        assert receipt["exact_training_resume_available"] and sha(receipt["path"])==receipt["sha256"]
        assert len(touched)==len(plan["training_labels"])
        material.append(f)
    destination=production.OUT/f"verified_{10000+count}.json"
    assert not destination.exists()
    write(destination,dict(utc=now(),job=job,step=10000+count,actual_updates=count,
        auxiliary_windows=len(touched),auxiliary_updates=sum(i["depth"] is not None for i in data),
        matched_initial_actions=len(start["action_windows"]),first_three_match=True,initial_placement_error_mm=start["placement_mm"],
        fixed_weight=weight,first_auxiliary=data[3],validation=points,log_prefix_sha256=trace_sha,
        original_clean_only=True,runs_completed=count==5000,
        sources={str(f):sha(f) for f in material}))
    print(destination,data[3],flush=True)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("updates",type=int,choices=(4,750,2500,5000))
    verify(a.parse_args().updates)
