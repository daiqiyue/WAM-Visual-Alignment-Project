"""Independently verify durable equal-case results while live Slurm shards continue."""

from collections import Counter
from pathlib import Path

from v33.common import digest,now,sha,write
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial
from v121_adapter_interpolation import evaluation as reference
from v227_clean_metric_geometry.depth import read

from .pair import ANCHOR,ARMS,BASE,CONTROL,IDENTITY,PRIMARY


def active_records(path,protocol):
    planfile=path/"plan.json"; plan=read(planfile); dispatch=path/"dispatch.json"
    assert plan["identity_sha256"]==digest({k:v for k,v in plan.items() if k!="identity_sha256"})
    jobs=read(dispatch)["jobs"]; valid={}; sources={str(planfile):sha(planfile)}
    for shard,job in jobs.items():
        status=path/f"shard{shard}/GPU_{job}/status.json"
        if not status.exists():
            continue
        raw=status.read_bytes(); import json
        state=json.loads(raw)
        assert str(state["job"])==job and state["eval_plan_sha256"]==plan["identity_sha256"]
        if not state["results"]:
            continue
        assert state["reset"]["all_four_exact"] and state["IPC"]["bitwise_equal_physical_actions"]
        assert state["model"]["sha256"]==plan["point"]["receipt"]["sha256"]
        expected=reference.cases_for_shard(protocol,int(shard))
        assert [r["case_id"] for r in state["results"]]==[r["case_id"] for r in expected[:len(state["results"])]]
        for case,reported in zip(expected,state["results"]):
            cid=case["case_id"]; target=path/"private_rollouts/rollouts"/case["suite"]/cid
            outcome=check_trial(target,case,state["model"],plan["protocol"],require_v94_observer=False)
            assert cid not in valid and outcome["success"]==reported["success"] and outcome["steps"]==reported["steps"]
            meta=read(target/"metadata.json");assert meta["eval_plan_sha256"]==plan["identity_sha256"]
            valid[cid]=outcome;sources[outcome["metadata"]]=outcome["metadata_sha256"]
        from hashlib import sha256
        sources[str(status)]=sha256(raw).hexdigest()
    return plan,valid,sources


def run():
    _,protocol=reference.checked(); old=read(ANCHOR)
    assert old["protocol"]==protocol["identity_sha256"] and old["complete_protocol"]
    evidence={k:active_records(v,protocol) for k,v in ARMS.items()}
    p,a,ac=evidence[PRIMARY];q,b,bc=evidence[CONTROL]
    assert q["matched_calibrated_plan"]==p["identity_sha256"]
    assert p["alpha"]==q["alpha"] and p["point"]==q["point"] and p["donor"]==q["donor"]
    rows=[]
    for r in old["rows"]:
        k=r["case_id"]
        if k not in a or k not in b:
            continue
        assert all(r[key]==a[k][key]==b[k][key] for key in IDENTITY)
        rows.append(dict(case=k,category=r["category"],suite=r["suite"],task=r["task_index"],anchor=r["candidate"],
                         raw=b[k]["success"],calibrated=a[k]["success"]))
    groups={}
    for tag in ("Clean","Plus","Light Conditions","Background Textures","Sensor Noise"):
        eq=[r for r in rows if r["category"]==tag or (tag=="Plus" and r["suite"]=="plus")]
        if not eq: continue
        pair=Counter((r["raw"],r["calibrated"]) for r in eq)
        groups[tag]=dict(cases=len(eq),success={k:sum(r[k] for r in eq) for k in ("anchor","raw","calibrated")},
                         calibrated_over_raw_gains=pair[0,1],calibrated_over_raw_losses=pair[1,0])
    totals={k:len(v[1]) for k,v in evidence.items()}
    path=BASE/"development"/f"verified_prefix_{len(rows):03}_{len(a):03}_{len(b):03}.json"
    if not path.exists():
        write(path,dict(utc=now(),protocol=old["protocol"],paired_cases=len(rows),completed_cases_by_arm=totals,
                        complete=len(rows)==140,rows=rows,groups=groups,sources={**ac,**bc,str(ANCHOR):sha(ANCHOR)}))
    print(path,groups,totals,flush=True)


if __name__=="__main__":
    run()
