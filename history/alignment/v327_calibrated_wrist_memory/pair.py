"""Compare complete, independently verified development shards against the anchor."""

from argparse import ArgumentParser

from v33.common import digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import paired
from v110_key_selected_evaluation.dispatch_ood import observe
from v227_clean_metric_geometry.depth import read
from v326_native_wrist_checkpoint_mix import mix

from . import calibration


BASE=calibration.BASE
ARMS={"calibrated_wrist_memory":BASE/"development","raw_wrist_memory":BASE/"raw_control/development"}
PRIMARY,CONTROL=ARMS
ANCHOR=mix.ANCHOR/"verified_paired_10k_clean20_plus120.json"
IDENTITY=("case_id","task_index","suite","category","init_state_id","policy_seed","protocol_sha256")


def load_arm(arm,anchor,sources):
    directory=ARMS[arm]
    plan_file=directory/"plan.json"
    plan=read(plan_file); sources[str(plan_file)]=sha(plan_file)
    assert plan["identity_sha256"]==digest({key:value for key,value in plan.items() if key!="identity_sha256"})
    assert plan["arm"]==arm and plan["protocol"]==anchor["protocol"]
    assert plan["cases"]==[r["case_id"] for r in anchor["rows"]]
    jobs=read(directory/"dispatch.json")["jobs"]
    rows={}
    for shard in range(7):
        file=directory/f"verified_shard{shard}.json"
        block=read(file)
        assert block["eval_plan_sha256"]==plan["identity_sha256"] and block["job"]==jobs[str(shard)]
        assert observe(block["job"])==("COMPLETED","0:0") and len(block["rows"])==20
        for row in block["rows"]:
            assert row["arm"]==arm and row["case_id"] not in rows
            rows[row["case_id"]]=row
        sources[str(file)]=sha(file)
    assert set(rows)==set(plan["cases"]) and len(rows)==140
    return plan,rows


def run(raw_only=False):
    anchor=read(ANCHOR)
    assert anchor["complete_protocol"] and len(anchor["rows"])==140
    arms=(CONTROL,) if raw_only else (PRIMARY,CONTROL)
    sources={str(ANCHOR):sha(ANCHOR)}
    evidence={arm:load_arm(arm,anchor,sources) for arm in arms}
    raw_plan=evidence[CONTROL][0]
    if not raw_only:
        cal_plan=evidence[PRIMARY][0]
        assert raw_plan["matched_calibrated_plan"]==cal_plan["identity_sha256"]
        assert all(raw_plan[k]==cal_plan[k] for k in ("alpha","point","donor","cases","renderer","replan_steps"))
    table,intersections={},[]
    for row in anchor["rows"]:
        compared=[evidence[arm][1][row["case_id"]] for arm in arms]
        assert all(other[field]==row[field] for field in IDENTITY for other in compared)
        intersections.extend((dict(row,arm="v184",success=row["candidate"]),*compared))
    strata={"Clean":20,"OOD":120,"Light Conditions":40,"Background Textures":40,"Sensor Noise":40}
    for tag,expected in strata.items():
        samples=[r for r in intersections if tag==r["category"] or (tag=="OOD" and r["suite"]=="plus")]
        assert len(samples)==expected*(1+len(arms))
        comparisons=((CONTROL,"v184"),) if raw_only else ((CONTROL,"v184"),(PRIMARY,CONTROL),(PRIMARY,"v184"))
        estimates={}
        for tested,reference in comparisons:
            block=[r for r in samples if r["arm"] in (tested,reference)]
            estimates[tested+"_vs_"+reference]=dict(**paired(block,reference,tested),
                                                      task_cluster_95pp=cluster_interval(block,reference,tested))
        table[tag]=dict(count=len(samples)//(len(arms)+1),
                        success={arm:sum(r["success"] for r in samples if r["arm"]==arm) for arm in (*arms,"v184")},
                        comparisons=estimates)
    out=BASE/"development"/("paired_raw_v184.json" if raw_only else "paired_calibrated_raw_v184.json")
    assert not out.exists()
    write(out,dict(utc=now(),setting="fixed exposed clean and Plus development",alpha=raw_plan["alpha"],
          fully_paired=len(intersections)==140*(len(arms)+1),verification_counts={arm:len(evidence[arm][1]) for arm in arms},
          metrics=table,rows=intersections,sources=sources,no_imputed_outcomes=True))
    print(table,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--raw-only",action="store_true")
    run(cli.parse_args().raw_only)
