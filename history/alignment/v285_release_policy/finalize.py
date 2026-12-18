"""Pair independent placement objectives, then archive the verified release checkpoint."""

import os
from pathlib import Path

from v33.common import now, sha, write
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v282_placement_policy import finalize as shared_archive
from v282_placement_policy.verify import paired_action

from . import production, verify


def outcome_summary(object_rows,release_rows):
    identity=("case_id","task_index","suite","category","init_state_id","policy_seed","protocol_sha256")
    cases=[]
    for a,b in zip(object_rows,release_rows,strict=True):
        assert all(a[k]==b[k] for k in (*identity,"matched","v184"))
        cases.append(dict({k:a[k] for k in identity}, object_aligned=a["candidate"], release_aligned=b["candidate"],
                          native15k=a["matched"],native10k=a["v184"]))
    assert len(cases)==140
    variables=("object_aligned","release_aligned","native15k","native10k")
    scope=("Clean","plus","Light Conditions","Background Textures","Sensor Noise")
    tab={}
    for category in scope:
        r=[i for i in cases if category in (i["suite"],i["category"])]
        counts={name:sum(x[name] for x in r) for name in variables}
        flips={}
        for aligned in variables[:2]:
            flips[aligned]={name:dict(gains=sum(x[aligned]>x[name] for x in r),regressions=sum(x[aligned]<x[name] for x in r))
                            for name in variables[2:]}
        tab[category]=dict(trials=len(r),successes=counts,paired_flips=flips)
    assert tab["Clean"]["trials"]==20 and tab["plus"]["trials"]==120
    return cases,tab


def main():
    p=production.checked()
    object_base=production.OBJECT_BASE
    d=read(production.OUT/"submission.json")
    o=read(object_base/"production/submission.json")
    for j in (o["training_job"],o["direct_job"],d["training_job"],d["direct_job"]):
        slurm_done(j)
    production.object_policy.finished_receipts(production.BASE.name)
    production.object_policy.finished_receipts(object_base.name)
    files=[object_base/"development/matched_results.json",production.BASE/"development/matched_results.json"]
    results=[read(f) for f in files]
    assert {r["protocol"] for r in results}=={p["protocol"]}
    cases,table=outcome_summary(*[r["rows"] for r in results])
    assert [r["case_id"] for r in cases]==p["cases"]
    folder=production.OUT/f"GPU_{d['training_job']}"
    z=read(production.OUT/"matched_placement_15000.json")
    assert z["plan"]==p["identity_sha256"] and sha(z["control"]["raw"])==z["control"]["raw_sha256"]
    a=folder/"validation_15000.json"
    b=object_base/"production"/f"GPU_{o['training_job']}"/"validation_15000.json"
    representation=verify.paired_placement(read(z["control"]["raw"]),read(a))
    action=paired_action(read(b),read(a))
    write(production.OUT/"paired_placement_object_release.json",dict(utc=now(),protocol=p["protocol"],cases=cases,
          development_only=True,summary=table,release_representation_vs_matched_native=representation,
          release_action_vs_object=action,source_sha256={str(f):sha(f) for f in (*files,a,b,Path(z["control"]["raw"]))}))
    c=read(folder/"checkpoint_12500_receipt.json")
    mid=read(production.OUT/"verified_12500.json")
    source=Path(c["path"])
    assert c["exact_training_resume_available"] and sha(source)==c["sha256"]
    assert mid["sources"][str(folder/"checkpoint_12500_receipt.json")]==sha(folder/"checkpoint_12500_receipt.json")
    target=production.ASSETS/"training"/source.name
    final=production.ASSETS/"training/checkpoint_15000.pt.gz"
    endpoint=read(folder/"completed.json")["point"]["receipt"]
    assert final.is_file() and sha(final)==endpoint["sha256"]
    with storage_snapshot_lock():
        cap=production.capacity()
        forecast=cap["projected_bytes"]+(0 if target.exists() else c["bytes"]+4096)
        admitted=cap["admitted"] and forecast<=cap["limit"]
        write(production.OUT/"midpoint_shared_admission.json",dict(utc=now(),forecast=forecast,admitted=admitted,
              active_shared_budget=cap,original_files_retained=True))
        if not admitted:
            print("MIDPOINT_RETAINED_IN_PERSONAL_SCRATCH",forecast,flush=True)
            return
        shared_archive.stage_checkpoint(source,target)
    assert sha(target)==c["sha256"]
    write(production.OUT/"shared_checkpoint_inventory.json",dict(utc=now(),plan=p["identity_sha256"],
          checkpoint_12500=dict(path=str(target),sha256=c["sha256"]),
          checkpoint_15000=dict(path=str(final),sha256=endpoint["sha256"]),retained_original=True))
    print(table,flush=True)


if __name__=="__main__":
    main()
