"""Independently count only durably recorded trials from the recovered evaluation chains."""

from collections import Counter
from argparse import ArgumentParser
from pathlib import Path

from v33.common import SHARED, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial
from v121_adapter_interpolation import evaluation as protocol_source
from v224_pose_surface_prior.paired_progress import ANCHOR, IDENTITY, NATIVE, load_proofs
from v227_clean_metric_geometry.depth import read

BASE = Path(__file__).resolve().parent


def inspect(name, launch, reference, original, baseline):
    label = launch["asset_basename"]
    out = BASE.parent / label / "development"
    if not (out/"dispatch.json").is_file() or not (out/"plan.json").is_file():
        return
    plan = read(out/"plan.json")
    dispatch = read(out/"dispatch.json")
    assert plan["protocol"] == reference["identity_sha256"] and dispatch["cpu_job"] == launch["dispatch"]
    completed, _, evidence = load_proofs(out)
    for key,job in dispatch["jobs"].items():
        shard = int(key)
        status_file = out/f"shard{shard}/GPU_{job}/status.json"
        if not status_file.is_file():
            continue
        state = read(status_file)
        assert state["eval_plan_sha256"] == plan["identity_sha256"] and str(state["job"]) == job
        model = state["model"]
        assert model["step"] == 15000 and model["sha256"] == plan["point"]["receipt"]["sha256"]
        if not state["results"]:
            continue
        assert state["reset"]["all_four_exact"] and state["IPC"]["bitwise_equal_physical_actions"]
        cases = protocol_source.cases_for_shard(reference,shard)
        assert [r["case_id"] for r in state["results"]] == [c["case_id"] for c in cases[:len(state["results"])]]
        for case,result in zip(cases,state["results"]):
            case_id = case["case_id"]
            if case_id in completed:
                continue
            assets = SHARED / "assets/cosmos_visual_alignment" / label / "evaluation/rollouts"
            dest = assets/case["suite"]/case_id
            row = check_trial(dest,case,model,plan["protocol"],require_v94_observer=False)
            meta = read(dest/"metadata.json")
            assert meta["eval_plan_sha256"]==plan["identity_sha256"]
            assert row["success"]==result["success"] and row["steps"]==result["steps"]
            completed[case_id] = row
            evidence[row["metadata"]] = row["metadata_sha256"]
    if not completed:
        return
    rows = []
    for cid in plan["cases"]:
        if cid not in completed:
            continue
        actual, old, matched = completed[cid],original[cid],baseline[cid]
        assert all(actual[key]==old[key]==matched[key] for key in IDENTITY)
        rows.append(dict(candidate=actual, original_10k=old["candidate"], matched_15k=matched["success"]))
    metrics = {}
    for key in ("Clean","plus","Light Conditions","Background Textures","Sensor Noise"):
        cohort = [r for r in rows if key in (r["candidate"]["suite"],r["candidate"]["category"])]
        if not cohort:
            continue
        result = {}
        for baseline_key in ("original_10k","matched_15k"):
            counts = Counter((r[baseline_key],r["candidate"]["success"]) for r in cohort)
            result[baseline_key] = dict(successes=sum(r[baseline_key] for r in cohort),
                                        gain=counts[0,1],loss=counts[1,0])
        metrics[key] = dict(cases=len(cohort),candidate=sum(r["candidate"]["success"] for r in cohort), **result)
    dest = BASE/f"{name}_prefix_{len(rows):03}.json"
    if not dest.exists():
        write(dest,dict(utc=now(),protocol=plan["protocol"],plan=plan["identity_sha256"],fixed_development_only=True,
                        metrics=metrics,rows=rows,sources={**evidence,str(ANCHOR):sha(ANCHOR)}))
    print(name, dest, metrics, flush=True)


def run(manifest):
    _, protocol = protocol_source.checked()
    old = read(ANCHOR)
    assert old["complete_protocol"] and old["protocol"]==protocol["identity_sha256"]
    earlier = {r["case_id"]:r for r in old["rows"]}
    matched,plan,_ = load_proofs(NATIVE)
    assert len(matched)==len(earlier)==140 and plan["protocol"]==old["protocol"]
    launch = read(manifest)
    for name in ("object","release","residual"):
        inspect(name,launch[name],protocol,earlier,matched)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,default=BASE/"submissions.json")
    run(parser.parse_args().manifest)
