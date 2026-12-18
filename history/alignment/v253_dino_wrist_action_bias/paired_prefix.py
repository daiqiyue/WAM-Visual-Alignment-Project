"""Audit real first actions and outcomes of already accepted DINO-attention rollouts."""

from collections import Counter
from pathlib import Path

import numpy as np

from v33.common import now, sha, write
from v33.evaluate import array_hash
from v216_contact_direct.live_readback import json_lines
from v224_pose_surface_prior.paired_progress import ANCHOR, IDENTITY, load_proofs
from v227_clean_metric_geometry.depth import read


BASE=Path(__file__).resolve().parent
OUT=BASE/"development"


def state_and_command(row):
    folder=Path(row["metadata"]).parent
    raw=folder/"actions.npy"
    assert sha(raw)==row["executed_action_array_sha256"] and sha(row["metadata"])==row["metadata_sha256"]
    accepted=read(folder/"canonical_start_guard.json")
    assert accepted["passed"]
    steps=row["steps"]
    commands=np.load(raw,allow_pickle=False)
    assert commands.ndim==2 and commands.shape==(steps,7) and steps>=8 and np.isfinite(commands).all()
    trace=json_lines(folder/"action_trace.jsonl")
    assert len(trace)==(steps+7)//8 and [r["chunk"] for r in trace]==list(range(len(trace)))
    for t in trace:
        assert t["video_seed"]==row["policy_seed"]+t["chunk"] and t["action_seed"]==t["video_seed"]+1
    first=commands[:8].copy()
    assert set(first[:,6]) <= {-1.,1.}
    first[:,6]=(first[:,6]<0.).astype(first.dtype)
    assert array_hash(first)==trace[0]["action_sha256"]
    timing=read(folder/"policy_timing.json")["seconds"]
    assert len(timing)==len(trace) and np.isfinite(timing).all()
    return folder,accepted["actual"],first,trace,float(np.median(timing))


def summarize(rows):
    flips=Counter((r["native"],r["candidate"]) for r in rows)
    return dict(cases=len(rows),native=sum(r["native"] for r in rows),candidate=sum(r["candidate"] for r in rows),
                gains=flips[0,1],regressions=flips[1,0],median_first_four_xyz_rms=float(np.median([r["first_four_xyz_rms"] for r in rows])),
                changed_first_commands=sum(r["first_chunk_differs"] for r in rows),
                median_candidate_case_latency_s=float(np.median([r["candidate_case_median_s"] for r in rows])),
                median_native_case_latency_s=float(np.median([r["native_case_median_s"] for r in rows])),
                actual_bias_chunks=sum(r["biased_chunks"] for r in rows))


def run():
    accepted,p,sources=load_proofs(OUT)
    ref_rows,ref_plan,ref_sources=load_proofs(ANCHOR.parent)
    baseline=read(ANCHOR)
    assert baseline["complete_protocol"] and baseline["protocol"]==p["protocol"]==ref_plan["protocol"]
    order=[r["case_id"] for r in baseline["rows"]]
    assert order==p["cases"]==ref_plan["cases"] and set(accepted)==set(order[:len(accepted)]) and set(ref_rows)==set(order)
    assert p["point"]["receipt"]["sha256"]==baseline["checkpoints"]["candidate"]
    rows=[]
    for old in baseline["rows"][:len(accepted)]:
        label=old["case_id"]
        orig=ref_rows[label]
        new=accepted[label]
        assert all(orig[k]==new[k] for k in (*IDENTITY,"perturbation"))
        assert orig["success"]==old["candidate"]
        assert orig["checkpoint_sha256"]==new["checkpoint_sha256"]
        work,state,commands,log,latency=state_and_command(new)
        _,state0,ref,log0,old_latency=state_and_command(orig)
        assert state==state0 and log[0]["video_seed"]==log0[0]["video_seed"]
        bias=json_lines(work/"workspace_prior_trace.jsonl")
        assert len(bias)==len(log) and [r["chunk"] for r in bias]==list(range(len(log)))
        assert all(0<r["cells"]<=196 and r["reader_calls"]==32 and 0<r["offset_span"]<=.694 for r in bias)
        delta=commands-ref
        rows.append(dict({k:orig[k] for k in IDENTITY},native=orig["success"],candidate=new["success"],
            native_case_median_s=old_latency,candidate_case_median_s=latency,first_chunk_differs=bool(np.any(delta)),
            first_four_xyz_rms=float(np.sqrt(np.mean(delta[:4,:3]**2))),biased_chunks=len(bias),
            clean_or_plus_commands_verified=True))
    groups={k:summarize(group) for k in ("Clean","plus","Light Conditions","Background Textures","Sensor Noise")
            if (group:=[r for r in rows if k in (r["category"],r["suite"])])}
    if rows:
        path=OUT/f"prefix_{len(rows)}_paired_action.json"
        if not path.exists():
            write(path,dict(utc=now(),status="verified_new_development_prefix",checkpoint=p["point"]["receipt"]["sha256"],
                            protocol=p["protocol"],metrics=groups,rows=rows,sources={**sources,**ref_sources,str(ANCHOR):sha(ANCHOR)}))
        print(path,groups,flush=True)


if __name__=="__main__":
    run()
