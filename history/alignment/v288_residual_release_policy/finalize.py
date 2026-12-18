"""Validate paired direct results and preserve the restorable checkpoints."""

from pathlib import Path

from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v282_placement_policy.finalize import stage_checkpoint
from v282_placement_policy.production import finished_receipts

from . import capacity, production, verify


def paired_recipes(results):
    keys = ("case_id","task_index","suite","category","init_state_id","policy_seed","protocol_sha256")
    labels = ("object_placement","absolute_release","visual_residual")
    cases = []
    for row in zip(*(r["rows"] for r in results),strict=True):
        base = row[0]
        assert all(all(base[k] == item[k] for k in (*keys,"matched","v184")) for item in row)
        cases.append(dict({k:base[k] for k in keys}, **{k:item["candidate"] for k,item in zip(labels,row,strict=True)},
                          native15000=base["matched"],native10000=base["v184"]))
    assert len({r["case_id"] for r in cases}) == 140
    metrics = {}
    names = (*labels,"native15000","native10000")
    for group in ("Clean","plus","Light Conditions","Background Textures","Sensor Noise"):
        group_cases = [r for r in cases if group in (r["suite"],r["category"])]
        residual = "visual_residual"
        table = dict(trials=len(group_cases), success={k:sum(r[k] for r in group_cases) for k in names}, paired={})
        for baseline in names:
            if baseline == residual:
                continue
            pairs = [dict(r,arm=k,success=r[k]) for r in group_cases for k in (baseline,residual)]
            table["paired"][baseline] = dict(gains=sum(r[residual]>r[baseline] for r in group_cases),
                  regressions=sum(r[residual]<r[baseline] for r in group_cases),
                  task_cluster_95pp=cluster_interval(pairs,baseline,residual))
        metrics[group] = table
    assert metrics["Clean"]["trials"] == 20 and metrics["plus"]["trials"] == 120
    return cases, metrics


def finalize():
    plan = production.checked()
    launch = read(production.OUT / "submission.json")
    for job in (launch["training_job"],launch["verification_job"],launch["direct_job"]):
        slurm_done(job)
    files,_ = finished_receipts(production.BASE.name)
    path = production.BASE / "development/matched_results.json"
    result = read(path)
    assert result["protocol"] == plan["protocol"] and [r["case_id"] for r in result["rows"]] == plan["cases"]
    assert len(result["rows"]) == 140 and sum(r["suite"]=="plus" for r in result["rows"]) == 120
    cohort = [branch.BASE / "development/matched_results.json" for branch in (production.placement,production.release)]
    for branch in (production.placement,production.release):
        prior,_ = finished_receipts(branch.BASE.name)
        files.extend(prior)
    comparisons = [read(f) for f in cohort]
    assert all(x["protocol"] == plan["protocol"] for x in comparisons)
    cases,metrics = paired_recipes([*comparisons,result])
    folder = production.OUT / f"GPU_{launch['training_job']}"
    readout = production.OUT / "matched_residual_release_15000.json"
    control = read(readout)
    assert control["plan"] == plan["identity_sha256"] and control["checkpoint"] == plan["control"]["receipt"]["sha256"]
    assert all(sha(f)==h for f,h in control["sources"].items())
    reference, = (Path(f) for f in control["sources"] if Path(f).name == "validation_15000.json")
    candidate = folder / "validation_15000.json"
    actual, native = read(candidate), read(reference)
    comparison = path.with_name("three_arm_comparison.json")
    write(comparison,dict(utc=now(),protocol=plan["protocol"],development_only=True,metrics=metrics,rows=cases,
                          residual_release_vs_native15000=verify.compare_cohorts(native,actual,plan["held_labels"]),
                          action_vs_native15000=verify.paired_action(native,actual),
                          sources={str(f):sha(f) for f in (*cohort,path,readout,reference,candidate)}))
    end = read(folder / "completed.json")["point"]["receipt"]
    shared = production.ASSETS / "training" / "checkpoint_15000.pt.gz"
    assert sha(shared) == end["sha256"]
    mid = folder / "checkpoint_12500_receipt.json"
    proof = read(production.OUT / "verified_12500.json")
    assert proof["sources"][str(mid)] == sha(mid)
    verify.checkpoint(mid)
    receipt = read(mid)
    source = Path(receipt["path"])
    target = shared.with_name(source.name)
    with storage_snapshot_lock():
        cap = capacity.capacity()
        forecast = cap["projected_bytes"] + (0 if target.exists() else receipt["bytes"]+4096)
        admitted = cap["admitted"] and forecast <= cap["limit"]
        write(production.OUT / "midpoint_shared_admission.json",dict(utc=now(),admitted=admitted,
              projected_bytes=forecast,baseline=cap,original_files_preserved=True))
        if admitted:
            stage_checkpoint(source,target)
            assert sha(target) == receipt["sha256"]
    write(production.OUT / "shared_checkpoint_inventory.json",dict(utc=now(),plan=plan["identity_sha256"],
          endpoint=dict(path=str(shared),sha256=end["sha256"]),
          midpoint=dict(path=str(target if admitted else source),sha256=receipt["sha256"],shared=admitted),
          development_scores=str(path),paired_scores=str(comparison),sources={str(x):sha(x) for x in (*files,path,comparison)}))
    print(result["metrics"],flush=True)


if __name__ == "__main__":
    finalize()
