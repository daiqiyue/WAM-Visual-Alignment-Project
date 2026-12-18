"""Independently pair completed direct cases while the remaining Slurm work runs."""

from pathlib import Path
from statistics import median

import numpy as np

from v33.common import now, sha, write
from v121_adapter_interpolation import evaluation as original
from v227_clean_metric_geometry.depth import read

from . import closed_loop as run


def get_trial(path, item, prior, plan):
    case = item["case_id"]
    meta = read(path/"metadata.json")
    trace = read(path/"action_trace.json")
    commands = np.load(path/"actions.npy",allow_pickle=False)
    planned = np.load(path/"planned_chunks.npy",allow_pickle=False)
    np.testing.assert_array_equal(commands,run.executed_prefixes(planned,meta["steps"]))
    assert len(planned) == len(trace) and trace[0]["action_sha256"] == plan["first_block_hash"][case]
    assert all(q["action_sha256"]==run.action_bytes(z) and q["video_seed"]==run.policy_seed(j)
               and q["action_seed"]==run.policy_seed(j)+1 and q["executed_step"]==4*j
               for j,(q,z) in enumerate(zip(trace,planned,strict=True)))
    assert read(path/"canonical_start_guard.json")["passed"] and read(path/"raw_initial_state_guard.json")["passed"]
    assert meta["status"] == "completed" and not meta["exceptions"] and meta["replan_steps"] == 4
    assert meta["success"] is item["success"] and meta["steps"] == item["steps"]
    assert meta["checkpoint_sha256"] == prior["checkpoint_sha256"] == plan["checkpoint"]["receipt"]["sha256"]
    assert meta["workspace_eval_sha256"]==plan["identity_sha256"]
    seconds = read(path/"policy_timing.json")["seconds"]
    baseline = read(Path(prior["metadata"]).with_name("policy_timing.json"))["seconds"]
    assert len(seconds)==len(trace) and len(baseline)==prior["action_chunks"]
    return dict(case_id=case,task=prior["task_index"],category=prior["category"],suite=prior["suite"],
                refresh=item["success"],native=bool(prior["success"]),refresh_steps=item["steps"],native_steps=prior["steps"],
                refresh_model_seconds_per_step=sum(seconds)/item["steps"],native_model_seconds_per_step=sum(baseline)/prior["steps"],
                refresh_plans=len(trace),native_plans=len(baseline),executed_sha256=sha(path/"actions.npy"))


def main():
    plan,protocol = run.checked()
    prior = {r["case_id"]:r for r in read(run.ANCHOR)["rows"] if r["arm"]=="query_free_wrist_alignment"}
    rows, shards = [], {}
    for shard in range(7):
        folder = run.OUT/f"shard{shard}"
        path = folder/"status.json"
        if not path.exists():
            continue
        status=read(path)
        saved=status["results"]
        expected=original.cases_for_shard(protocol,shard)[:len(saved)]
        assert [r["case_id"] for r in saved]==[c["case_id"] for c in expected]
        assert status["plan"]==plan["identity_sha256"]
        shards[str(shard)]=dict(job=status["job"],finished_cases=len(saved))
        for item in saved:
            key=item["case_id"]
            rows.append(get_trial(folder/key,item,prior[key],plan))
    assert [r["case_id"] for r in rows] == [k for k in plan["cases"] if k in {r["case_id"] for r in rows}]
    metrics={}
    for name in ("Clean","plus","Light Conditions","Background Textures","Sensor Noise"):
        cases=[r for r in rows if name in (r["suite"],r["category"])]
        metrics[name]=dict(n=len(cases),refresh=sum(r["refresh"] for r in cases),native=sum(r["native"] for r in cases),
                           gains=sum(r["refresh"]>r["native"] for r in cases),regressions=sum(r["refresh"]<r["native"] for r in cases))
        if cases:
            diff=[r["refresh_model_seconds_per_step"]/r["native_model_seconds_per_step"] for r in cases]
            metrics[name]["median_paired_model_time_ratio_per_executed_step"]=median(diff)
    dest=run.OUT/f"progress_verified_{len(rows):03}.json"
    if not dest.exists():
        write(dest,dict(utc=now(),plan=plan["identity_sha256"],only_cases_completed_so_far=True,
                        artifacts_executed_and_checked=len(rows),shards=shards,metrics=metrics,rows=rows))
    print(metrics,flush=True)


if __name__ == "__main__":
    main()
