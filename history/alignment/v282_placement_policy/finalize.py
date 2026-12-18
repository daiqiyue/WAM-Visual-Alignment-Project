"""Pair scored policies, compare physical readouts, and archive the intermediate checkpoint."""

import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

from v33.common import now, sha, write
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v263_wrist_mass_preserving import development as mass

from . import coverage_analysis, production, verify


def stage_checkpoint(source, target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        assert sha(target)==sha(source)
        return
    file=None
    try:
        with source.open("rb") as inp, NamedTemporaryFile(dir=target.parent, prefix=target.name+".",delete=False) as out:
            file=Path(out.name)
            shutil.copyfileobj(inp,out,length=8<<20)
            out.flush()
        assert sha(file)==sha(source)
        # The active project storage lock protects these operation-level budgets.
        assert not target.exists()
        os.replace(file,target)
    finally:
        if file is not None:
            file.unlink(missing_ok=True)


def finalize():
    p=production.checked()
    launch=read(production.OUT/"submission.json")
    completed_jobs=set()
    for name in (mass.BASE.name,production.BASE.name):
        _,jobs=production.finished_receipts(name)
        completed_jobs.update(jobs)
    verify_job=(production.BASE/"verify_submission.txt").read_text().strip()
    control_jobs=(production.BASE/"control_submission.txt").read_text().splitlines()
    replacement=production.BASE/"control_audit_recovery_submission.txt"
    if replacement.is_file():
        control_jobs[1]=replacement.read_text().strip()
    for job in (launch["training_job"],verify_job,*control_jobs):
        slurm_done(job)
    assert launch["direct_job"] in completed_jobs
    middle=read(production.OUT/"verified_12500.json")
    done=read(production.OUT/"verified_15000.json")
    assert middle["actual_updates"]==2500 and done["actual_updates"]==5000
    archive=production.OUT/f"GPU_{launch['training_job']}"
    compare=read(production.OUT/"matched_placement_15000.json")
    assert compare["plan"] == p["identity_sha256"] and compare["control"]["checkpoint"]==p["control"]["receipt"]["sha256"]
    assert sha(compare["control"]["raw"])==compare["control"]["raw_sha256"]
    raw=archive/"validation_15000.json"
    result=verify.paired_placement(read(compare["control"]["raw"]),read(raw))
    write(production.OUT/"placement_versus_matched_native.json",dict(utc=now(), placement_mm=result,
         source_sha256={str(f):sha(f) for f in (compare["control"]["raw"],raw)},plan=p["identity_sha256"]))
    coverage_analysis.compare()
    receipt=archive/"checkpoint_12500_receipt.json"
    item=read(receipt)
    assert item["exact_training_resume_available"] and middle["sources"][str(receipt)]==sha(receipt)
    source=Path(item["path"])
    assert source.stat().st_size==item["bytes"] and sha(source)==item["sha256"]
    target=production.ASSETS/"training"/source.name
    final=production.ASSETS/"training/checkpoint_15000.pt.gz"
    proof=read(archive/"completed.json")["point"]["receipt"]
    assert final.is_file() and sha(final)==proof["sha256"]
    with storage_snapshot_lock():
        capacity=production.capacity()
        current=os.environ["SLURM_JOB_ID"]
        concurrent={row["job"]:row["name"] for row in capacity["scoped_jobs"] if str(row["job"])!=current}
        remaining=0 if target.exists() else item["bytes"]+4096
        projected=capacity["projected_bytes"]-capacity["mass_remaining"]+remaining
        eligible=(not capacity["unregistered_project_writers"] and capacity["allocated_unique_inode"] <= capacity["limit"]
                  and projected <= capacity["limit"])
        write(production.OUT/"midpoint_shared_admission.json",dict(utc=now(),target=str(target),remaining_bytes=remaining,
              reservations=capacity,retired_only_terminal_mass_unused_bytes=capacity["mass_remaining"],
              projected_bytes=projected,active_writers=concurrent,admitted=eligible, old_files_preserved=True))
        if not eligible:
            print("MIDPOINT_RETAINED_IN_PERSONAL_SCRATCH",projected,concurrent,flush=True)
            return
        stage_checkpoint(source,target)
    assert sha(target)==item["sha256"]
    write(production.OUT/"shared_checkpoint_inventory.json",dict(utc=now(),plan=p["identity_sha256"],
            checkpoint_12500=dict(path=str(target),sha256=item["sha256"]),
            checkpoint_15000=dict(path=str(final),sha256=proof["sha256"]),retained_original=True))
    print("SHARED_CHECKPOINTS_VERIFIED", flush=True)


if __name__=="__main__":
    finalize()
