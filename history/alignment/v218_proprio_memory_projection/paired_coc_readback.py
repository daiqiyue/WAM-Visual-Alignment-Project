"""Independently reconcile completed same-device rollouts and their executed commands."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

from v33.common import digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v166_clean_object_motion_readout.probe import read


BASE = Path(__file__).resolve().parent


def verify(row, plan):
    directory = Path(row["path"])
    assert sha(directory/"metadata.json")==row["metadata_sha256"]
    assert sha(directory/"actions.npy")==row["actions_sha256"]
    raw = read(directory/"metadata.json")
    assert raw["status"]=="completed" and raw["reset_and_all_chunk_seeds_verified"]
    assert (raw["success"],raw["steps"]) == (row["success"],row["steps"])
    trial=read(directory/"trial_contract.json")
    assert (trial["case_id"],trial["arm"],trial["checkpoint_sha256"],trial["protocol_sha256"]) == (
        row["case"],row["arm"],plan["checkpoint"],plan["identity_sha256"])
    reset=read(directory/"reset.json")
    assert reset["gripper_history_cleared"] and reset["counter"]==reset["reference_cache_entries_after"]==0
    first=read(directory/"canonical_start_guard.json")
    assert first["passed"] and row["state"]==first["actual"]==first["paired_actual"]
    assert first["numerical_residual"] <= plan["max_reference_state_delta"]
    physical=np.load(directory/"initial_sim_state.npy",allow_pickle=False)
    assert sha256(physical.tobytes()).hexdigest() == row["state"]["post_warmup_simulator_state_sha256"]
    executed=np.load(directory/"actions.npy",allow_pickle=False)
    assert executed.shape==(row["steps"],7) and np.isfinite(executed).all()
    assert np.isin(executed[:,6],(-1,1)).all()
    executed[:,6]=(1-executed[:,6])/2
    with (directory/"action_trace.jsonl").open() as stream:
        trace=[json.loads(line) for line in stream]
    assert len(trace)==(len(executed)+7)//8
    count=len(executed)//8
    for i,record in enumerate(trace):
        assert (record["chunk"],record["counter_before"],record["video_seed"],record["action_seed"]) == (i,i,7+i,8+i)
        if i<count:
            assert sha256(executed[8*i:8*(i+1)].tobytes()).hexdigest()==record["action_sha256"], (row["case"],row["arm"],i)
    return count


def run(root=BASE):
    plan=read(BASE/"paired_coc_plan.json")
    submitted=read(root/"paired_coc_dispatch.json")
    assert plan["identity_sha256"]==submitted["plan"]
    assert len(set(plan["smoke_cases"]))==5 and len(set(plan["full_cases"]))==140
    assert set(plan["smoke_cases"]) <= set(plan["full_cases"])
    jobs={"smoke":submitted["smoke"],**submitted["shards"]}
    pairs=defaultdict(dict)
    source={}
    command_count=0
    for label,job in jobs.items():
        if observe(job)!=("COMPLETED","0:0"):
            continue
        path=root/f"PAIRED_{job}"/"completed.json"
        report=read(path)
        assert report["plan"]==submitted["plan"] and report["job"]==job and report["distinct_same_node_protocol"]
        assert report["shared_writes"]==report["training_updates"]==0
        if label=="smoke":
            expected=plan["smoke_cases"]
        else:
            i=int(label)
            expected=[cid for cid in plan["full_cases"][20*i:20*(i+1)] if cid not in plan["smoke_cases"]]
        assert {(r["case"],r["arm"]) for r in report["rows"]} == {
            (cid,arm) for cid in expected for arm in plan["arm_order"]}
        assert len(report["rows"])==len(expected)*len(plan["arm_order"])
        for row in report["rows"]:
            assert row["arm"] not in pairs[row["case"]]
            command_count+=verify(row,plan)
            pairs[row["case"]][row["arm"]]=row
        source[label]={"job":job,"sha256":sha(path)}
    if not pairs:
        print("No completed same-device paired trials yet")
        return
    categories=defaultdict(list)
    for case, group in pairs.items():
        assert set(group)==set(plan["arm_order"])
        native=group["native"]
        assert all(r["category"]==native["category"] and r["suite"]==native["suite"] and r["state"]==native["state"] for r in group.values())
        categories[native["category"]].append(case)
        if native["suite"]=="plus":
            categories["Plus"].append(case)
    totals={}
    for category,cases in categories.items():
        scores={arm:sum(pairs[c][arm]["success"] for c in cases) for arm in plan["arm_order"]}
        delta={arm:dict(gains=[c for c in cases if pairs[c][arm]["success"] and not pairs[c]["native"]["success"]],
                        losses=[c for c in cases if pairs[c]["native"]["success"] and not pairs[c][arm]["success"]])
               for arm in plan["arm_order"][1:]}
        totals[category]=dict(cases=len(cases),successes=scores,changes_vs_native=delta)
    evidence=dict(utc=now(),plan=submitted["plan"],cases=len(pairs),full_protocol=len(pairs)==140,
                  scope="same-L40S paired exposed development",jobs=source,completed_action_blocks_verified=command_count,
                  metrics=totals,pairs=dict(pairs))
    key=digest(sorted(pairs))[:10]
    result=root/f"paired_coc_verified_{len(pairs)}_{key}.json"
    if result.exists():
        assert {k:v for k,v in evidence.items() if k!="utc"} == {k:v for k,v in read(result).items() if k!="utc"}
    else:
        write(result,evidence)
    print(result,totals,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--recovered",action="store_true")
    run(BASE/"paired_recovery" if cli.parse_args().recovered else BASE)
