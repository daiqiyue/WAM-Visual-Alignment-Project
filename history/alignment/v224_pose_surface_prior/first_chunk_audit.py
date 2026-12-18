"""Compare the first planned and executed commands at identical simulator starts."""

from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

from v33.common import now, sha, write

from .paired_progress import ANCHOR, BASE, POSE, IDENTITY, load_proofs, read


def first_json(path):
    with path.open() as f:
        return json.loads(next(f))


def actions(directory):
    commands=np.load(directory/"actions.npy",allow_pickle=False)
    assert commands.ndim==2 and commands.shape[1]==7 and len(commands)>=8 and np.isfinite(commands).all()
    initial=commands[:8].copy()
    assert np.isin(initial[:,6],[-1,1]).all()
    initial[:,6]=initial[:,6]<0
    trace=first_json(directory/"action_trace.jsonl")
    assert trace["chunk"]==0 and trace["shape"]==[8,7] and trace["all_finite"]
    assert hashlib.sha256(initial.tobytes()).hexdigest()==trace["action_sha256"]
    guard=read(directory/"canonical_start_guard.json")
    assert guard["passed"]
    return initial,trace,guard["actual"]


def run():
    current,plan,sources=load_proofs(POSE)
    archive=read(ANCHOR)
    assert plan["protocol"]==archive["protocol"] and plan["point"]["receipt"]["sha256"]==archive["checkpoints"]["candidate"]
    counters=Counter()
    rows=[]
    for old in archive["rows"]:
        case=old["case_id"]
        if case not in current: continue
        new=current[case]
        assert all(new[k]==old[k] for k in IDENTITY)
        old_path=Path(old["candidate_video"]).parent
        new_path=Path(new["metadata"]).parent
        a,a_trace,a_start=actions(old_path)
        b,b_trace,b_start=actions(new_path)
        assert a_start==b_start and all(a_trace[k]==b_trace[k] for k in ("video_seed","action_seed","shape","chunk"))
        chosen=first_json(new_path/"workspace_prior_trace.jsonl")
        assert chosen["chunk"]==0
        changed=bool(chosen["cells"])
        identical=np.array_equal(a,b)
        counters[f"{'selected' if changed else 'native_fallback'}_{'exact' if identical else 'different'}"]+=1
        measured=np.sqrt(np.mean(np.square(b[:,:3]-a[:,:3])))
        rows.append(dict(case_id=case,category=new["category"],cells=chosen["cells"],same_physical_commands=identical,
                         translation_rms=float(measured),gripper_changes=int((a[:,6]!=b[:,6]).sum()),
                         checkpoint_sha256=new["checkpoint_sha256"],start=a_start,
                         source_sha256={str(f):sha(f) for f in (old_path/"action_trace.jsonl",new_path/"action_trace.jsonl",new_path/"workspace_prior_trace.jsonl")}))
    assert rows
    by_category={}
    for cat in sorted({r["category"] for r in rows}):
        subset=[r for r in rows if r["category"]==cat]
        by_category[cat]=dict(cases=len(subset),selected=sum(r["cells"]>0 for r in subset),
                              exact_when_fallback=sum(not r["cells"] and r["same_physical_commands"] for r in subset),
                              median_translation_rms=median(r["translation_rms"] for r in subset))
    path=BASE/f"first_chunk_readback_{len(rows)}.json"
    result=dict(utc=now(),cases=len(rows),first_chunk_status=counters,by_category=by_category,rows=rows,
                only_accepted_fixed_rollouts=True,source_sha256={**sources,str(ANCHOR):sha(ANCHOR)})
    if not path.exists(): write(path,result)
    print(path,counters,by_category,flush=True)


if __name__=="__main__": run()
