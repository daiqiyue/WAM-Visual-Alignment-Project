"""Verify completed spatial-envelope trials against the fixed v184 starts."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
OUT = BASE / "development"
ARM = "current_spatial_envelope"
ANCHOR = BASE.parent / "v184_query_free_wrist_policy/development"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def result(rows):
    return dict(cases=len(rows), candidate=sum(x["success"] for x in rows),
                v184=sum(x["anchor_success"] for x in rows),
                candidate_only=sum(x["success"] and not x["anchor_success"] for x in rows),
                v184_only=sum(not x["success"] and x["anchor_success"] for x in rows),
                cases_edited=sum(x["edited_chunks"]>0 for x in rows),
                action_sequences_identical=sum(x["same_entire_action_array"] for x in rows))


def snapshot(out):
    dispatch,registry=read(OUT/"dispatch.json"),read(OUT/"registry.json")
    plan=read(OUT/ARM/"plan.json")
    assert registry["identity_sha256"]==dispatch["registry"]
    assert plan["identity_sha256"]==registry["arms"][ARM]["identity_sha256"]
    files=[ANCHOR/f"verified_shard{i}.json" for i in range(7)]
    refs={r["case_id"]:r for f in files for r in read(f)["rows"]}
    assert list(refs)==plan["cases"]
    jobs=dispatch["arms"][ARM]["jobs"]
    budget=read(OUT/ARM/"budget.json")
    history={str(x["key"]):str(x["job"]) for x in budget["history"] if "finished_ns" in x}
    rows,groups=[],defaultdict(list)
    for index, case in enumerate(plan["cases"]):
        job=jobs.get(str(index//20))
        if case not in history or history[case]!=job:
            continue
        r=refs[case]
        old=Path(r["metadata"]).parent
        current=OUT/ARM/"private_rollouts/rollouts"/r["suite"]/case
        m=read(current/"metadata.json")
        assert m["status"]=="completed" and m["GPU_job"]==job and not m["exceptions"]
        assert m["eval_plan_sha256"]==plan["identity_sha256"] and m["reset_and_all_chunk_seeds_verified"]
        assert all(m[k]==r[k] for k in ("case_id","suite","category","task_index","init_state_id",
                                        "checkpoint_sha256","protocol_sha256"))
        a,b=[read(d/"canonical_start_guard.json") for d in (current,old)]
        assert a["passed"] and b["passed"] and a["actual"]==b["actual"]
        reset=read(current/"reset.json")
        assert reset["counter"]==reset["action_chunk_index"]==reset["reference_cache_entries_after"]==0
        assert reset["RNG_seed"]==r["policy_seed"]
        trace_file=current/"spatial_envelope_trace.jsonl"
        trace=[json.loads(line) for line in trace_file.read_text().splitlines()]
        commands=[json.loads(line) for line in (current/"action_trace.jsonl").read_text().splitlines()]
        assert len(trace)==len(commands)==(m["steps"]+7)//8
        assert all(x["chunk"]==j and x["policy_seed"]==r["policy_seed"]+j and
                   x["fit_sha256"]==plan["atlas_sha256"] and 0<=x["edited_layer_views"]<=16
                   for j,x in enumerate(trace))
        assert sha(old/"actions.npy")==r["executed_action_array_sha256"]
        actions,base=[np.load(d/"actions.npy",allow_pickle=False) for d in (current,old)]
        assert actions.shape==(m["steps"],7) and np.isfinite(actions).all()
        assert np.isin(actions[:,6],(-1,1)).all()
        for j, log in enumerate(commands):
            assert log["video_seed"]==r["policy_seed"]+j and log["action_seed"]==r["policy_seed"]+j+1
            chunk=actions[j*8:(j+1)*8].copy()
            if len(chunk)==8:
                chunk[:,6]=chunk[:,6]<0
                assert sha256(chunk.tobytes()).hexdigest()==log["action_sha256"]
        common=min(len(actions),len(base))
        first=next((j for j in range(common) if not np.array_equal(actions[j],base[j])),None)
        first_edit=next((j for j,x in enumerate(trace) if x["edited_layer_views"]),None)
        if first is not None:
            assert first_edit is not None and first//8>=first_edit
        if first_edit is None:
            assert np.array_equal(actions,base)
        row=dict(case=case,task=r["task_index"],category=r["category"],job=job,
                 success=bool(m["success"]),anchor_success=bool(r["success"]),
                 edited_chunks=sum(x["edited_layer_views"]>0 for x in trace),
                 first_edit=first_edit,first_action_difference=first,
                 same_entire_action_array=bool(np.array_equal(actions,base)),
                 metadata_sha256=sha(current/"metadata.json"),trace_sha256=sha(trace_file),
                 actions_sha256=sha(current/"actions.npy"))
        rows.append(row)
        groups[r["category"]].append(row)
        if r["suite"]=="plus":
            groups["Plus"].append(row)
    proof=dict(fixed_protocol=plan["identity_sha256"],actual_completed=len(rows),complete_development=len(rows)==140,
               results={k:result(v) for k,v in groups.items()},rows=rows,reference_sources={str(f):sha(f) for f in files})
    with out.open("x") as stream:
        json.dump(proof,stream,indent=2)
        stream.write("\n")
    print(proof["results"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    snapshot(p.parse_args().output)
