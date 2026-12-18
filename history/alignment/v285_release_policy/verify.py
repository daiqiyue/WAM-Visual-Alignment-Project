"""Independently verify the clean release continuation and matched readout."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v229_wrist_depth_policy import prepare as matched
from v232_wrist_height_policy.verify_intermediate import compare
from v276_expert_release_waypoint import readout
from v282_placement_policy import control_readback
from v282_placement_policy.verify import paired_action, rows

from . import production


def paired_placement(reference,candidate):
    pairs=list(zip(reference["placement"],candidate["placement"],strict=True))
    assert len(pairs)==103
    values=[]
    for a,b in pairs:
        assert a["window"]==b["window"] and a["target"]==b["target"] and a["window"]["split"]=="validation"
        values.append((a["window"]["episode_index"],a["error_mm"],b["error_mm"]))
    result=compare(values)
    assert result["episodes"]==53
    return result


def verify(count):
    p=production.checked()
    submission=read(production.OUT/"submission.json")
    assert submission["identity_sha256"]==p["identity_sha256"]
    job=submission["training_job"]
    path=production.OUT/f"GPU_{job}"
    early=path/"validation_10000.json"
    calibration=path/"calibration.json"
    start=read(early)
    assert start["action_windows"]==read(matched.NATIVE/"initial.json")["action_windows"]
    assert len(start["placement"])==103
    cal=read(calibration)
    assert cal["examples"]==p["gradient_qualification"] and cal["coefficient"]==p["auxiliary_weight"]
    assert cal["original_clean_train_only"] and all(r["future_gradient_zero"] for r in cal["examples"])
    ratios=[r["gradient"]["depth_norm"]/r["gradient"]["native_norm"] for r in cal["examples"]]
    median,p95=(np.quantile(ratios,v) for v in (.5,.95))
    assert len(ratios)==18 and np.isclose(cal["coefficient"], min(1.,.05/median,.20/p95),rtol=1e-12)
    trace=path/"updates.jsonl"
    trace_hash, prefix=rows(trace,count)
    _,reference=rows(matched.NATIVE/"updates.jsonl",3)
    fields=("step","key","video","action")
    assert all([a[k] for k in fields]==[b[k] for k in fields] for a,b in zip(prefix[:3],reference,strict=True))
    assert prefix[3]["direct_wrist_tiles"]==392
    support=set()
    for row,spec in zip(prefix,p["schedule"]):
        assert (row["step"],row["key"])==(spec["index"]+1,spec["key"])
        if spec["wrist"] is None:
            assert row["depth"] is None and row["weighted_depth_gradient"] is None
        else:
            assert np.isfinite(row["depth"]) and row["weighted_depth_gradient"]>0
            support.add(spec["wrist"])
    sources=[Path(__file__),production.PLAN,early,calibration,production.OUT/"submission.json"]
    milestones={}
    for count_point in (750,2500,5000):
        if count<count_point:
            continue
        step=10000+count_point
        f=path/f"validation_{step}.json"
        d=read(f)
        expected=dict(release_vs_anchor=paired_placement(start,d),action_vs_anchor=paired_action(start,d))
        ref=matched.NATIVE/f"validation_{step}.json"
        if ref.exists():
            expected["action_vs_native"]=paired_action(read(ref),d)
            sources.append(ref)
        sources.append(f)
        milestones[str(step)]=expected
    if count==2500:
        mid=path/"checkpoint_12500_receipt.json"
        receipt=read(mid)
        assert receipt["exact_training_resume_available"] and sha(receipt["path"])==receipt["sha256"]
        sources.append(mid)
    if count==5000:
        slurm_done(job)
        f=path/"completed.json"
        d=read(f)
        assert d["plan"]==p["identity_sha256"] and d["point"]["full_restore_exact"] and d["no_teacher_in_policy"]
        assert d["new_updates"]==5000 and d["coverage"]["unique_episodes"]==308 and len(support)==470
        assert d["updates_sha256"]==sha(trace)==trace_hash and d["point"]["validation_sha256"]==sha(d["point"]["validation"])
        receipt=d["point"]["receipt"]
        assert receipt["exact_training_resume_available"] and sha(receipt["path"])==receipt["sha256"]
        sources.append(f)
    path=production.OUT/f"verified_{10000+count}.json"
    assert not path.exists()
    write(path,dict(utc=now(),job=job,plan=p["identity_sha256"],step=10000+count,
                actual_updates=count,auxiliary_windows=len(support),auxiliary_updates=sum(r["depth"] is not None for r in prefix),
                matched_initial_actions=len(start["action_windows"]),first_three_match=True,initial_release_error_mm=start["placement_mm"],
                fixed_weight=cal["coefficient"],first_auxiliary=prefix[3],validation=milestones,source_log_prefix_sha256=trace_hash,
                original_clean_only=True,runs_completed=count==5000,sources={str(f):sha(f) for f in sources}))
    print(path,flush=True)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("verify","control","control_audit"))
    a.add_argument("key",nargs="?")
    args=a.parse_args()
    if args.stage=="verify":
        count=int(args.key)
        assert count in (4,750,2500,5000)
        verify(count)
    else:
        from sys import modules

        with patch.multiple(control_readback,production=production,registered=readout,verify=modules[__name__]):
            control_readback.run() if args.stage=="control" else control_readback.audit(args.key)
