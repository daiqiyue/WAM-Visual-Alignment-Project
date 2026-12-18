"""Independently compare completed fused cases with both unmodified controls."""

import numpy as np

from v33.common import now, sha, write
from v227_clean_metric_geometry.depth import read
from v289_observation_refresh import closed_loop as baseline
from v289_observation_refresh.inspect_progress import get_trial

from . import closed_loop as scoring
from .mixer import MidpointMixer


def inspect_case(folder,item,anchor,refresh,plan):
    cid=item["case_id"]
    source=get_trial(folder,item,anchor,plan)
    raw=np.load(folder/"raw_unmixed_chunks.npy",allow_pickle=False)
    executed=np.load(folder/"planned_chunks.npy",allow_pickle=False)
    mix=read(folder/"mixing.json")
    assert mix["raw_sha256"]==sha(folder/"raw_unmixed_chunks.npy") and mix["coefficient"]==plan["coefficient"]
    state=MidpointMixer(plan["coefficient"])
    for i,(a,b,used) in enumerate(zip(raw,executed,mix["used"],strict=True)):
        actual,enabled=state.apply(a,baseline.policy_seed(i))
        np.testing.assert_array_equal(actual,b)
        assert used is enabled
    assert baseline.action_bytes(raw[0])==plan["first_block_hash"][cid]
    assert source["case_id"]==refresh["case_id"] and source["native"]==bool(refresh["native"])
    return dict(source,fused=source["refresh"],four_step=refresh["refresh"],four_step_steps=refresh["refresh_steps"],
                fused_midpoints=sum(mix["used"]),raw_plan_sha256=mix["raw_sha256"])


def main():
    p, protocol=scoring.checked()
    prev,_=baseline.checked()
    path=baseline.OUT/"verified.json"
    exact=read(path)
    assert exact["plan"]==prev["identity_sha256"] and exact["new_score_count"]==140
    refresh={r["case_id"]:r for r in exact["rows"]}
    native={r["case_id"]:r for r in read(baseline.ANCHOR)["rows"] if r["arm"]=="query_free_wrist_alignment"}
    rows=[]
    for shard in range(7):
        d=scoring.OUT/f"shard{shard}"
        status=d/"status.json"
        if not status.is_file():
            continue
        s=read(status)
        entries=s["results"]
        assert s["plan"]==p["identity_sha256"]
        assert [r["case_id"] for r in entries]==[r["case_id"] for r in baseline.original.cases_for_shard(protocol,shard)[:len(entries)]]
        for row in entries:
            k=row["case_id"]
            rows.append(inspect_case(d/k,row,native[k],refresh[k],p))
    metrics={}
    for category in ("Clean","plus","Light Conditions","Background Textures","Sensor Noise"):
        part=[r for r in rows if category in (r["suite"],r["category"])]
        outcomes={k:sum(r[k] for r in part) for k in ("fused","native","four_step")}
        changes={k:dict(gain=sum(r["fused"] and not r[k] for r in part),loss=sum(not r["fused"] and r[k] for r in part))
                 for k in ("native","four_step")}
        metrics[category]=dict(n=len(part),success=outcomes,changes=changes)
    out=scoring.OUT/f"progress_verified_{len(rows):03}.json"
    if not out.exists():
        write(out,dict(utc=now(),plan=p["identity_sha256"],four_step_source_sha256=sha(path),
                       valid_completed_subset=True,metrics=metrics,rows=rows))
    print(metrics,flush=True)


if __name__=="__main__":
    main()
