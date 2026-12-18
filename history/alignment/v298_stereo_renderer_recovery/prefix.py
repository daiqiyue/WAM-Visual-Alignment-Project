"""Independently pair all durably reported stereo cases against the frozen native anchor."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial
from v227_clean_metric_geometry.depth import read
from v294_stereo_action_reader import development as stereo

BASE = Path(__file__).resolve().parent
OBS = stereo.runner
KEYS = ("case_id","suite","category","task_index","init_state_id","policy_seed","protocol_sha256")


def run():
    with patch.multiple(OBS,OUT=stereo.OUT,PLAN=stereo.PLAN,ARM=stereo.ARM,ASSET_ROOT=stereo.ASSETS):
        p,protocol=OBS.checked()
    d=read(stereo.OUT/"dispatch.json")
    old=read(stereo.pairing.ANCHOR)
    assert old["complete_protocol"] and p["protocol"]==old["protocol"]
    assert old["checkpoints"]["candidate"]==p["point"]["receipt"]["sha256"]
    anchors={r["case_id"]:r for r in old["rows"]}
    results,proofs=[],{}
    for key,job in sorted(d["jobs"].items(),key=lambda pair:int(pair[0])):
        shard=int(key)
        path=stereo.OUT/f"shard{shard}"/f"GPU_{job}"/"status.json"
        if not path.is_file():
            continue
        snapshot=path.read_bytes()
        state=json.loads(snapshot)
        assert state["eval_plan_sha256"]==p["identity_sha256"] and state["job"]==job
        if not state["results"]:
            continue
        assert state["fingerprint"]==p["point"]["fingerprint"]
        assert state["reset"]["all_four_exact"] and state["IPC"]["bitwise_equal_physical_actions"]
        cases=stereo.reference.cases_for_shard(protocol,shard)
        if shard:
            assert read(path.parent/"renderer/glass_renderer_contract.json")["identity_sha256"]==p["renderer"]
        model=state["model"]
        assert model["arm"]==stereo.ARM and model["sha256"]==p["point"]["receipt"]["sha256"]
        for case,raw in zip(cases,state["results"]):
            uid=case["case_id"]
            assert raw["case_id"]==uid
            dest=stereo.ASSETS/"rollouts"/case["suite"]/uid
            row=check_trial(dest,case,model,protocol["identity_sha256"],require_v94_observer=False)
            native=anchors[uid]
            assert all(native[k]==row[k] for k in KEYS)
            assert row["success"]==raw["success"] and row["steps"]==raw["steps"]
            assert read(dest/"metadata.json")["eval_plan_sha256"]==p["identity_sha256"]
            trace=dest/"workspace_prior_trace.jsonl"
            assert (row["steps"]+7)//8==len(trace.read_text().splitlines())
            results.append(dict(case=uid,group=row["category"],suite=row["suite"],native=native["candidate"],
                                candidate=row["success"],steps=row["steps"],metadata=row["metadata"],
                                metadata_sha256=row["metadata_sha256"],video=row["video"]))
        proofs[str(path)]=sha256(snapshot).hexdigest()
    assert len({r["case"] for r in results})==len(results)
    summary={}
    for label in ("Clean","plus","Light Conditions","Background Textures","Sensor Noise"):
        rows=[r for r in results if label in (r["suite"],r["group"])]
        if rows:
            flips=Counter((r["native"],r["candidate"]) for r in rows)
            summary[label]=dict(cases=len(rows),native=sum(r["native"] for r in rows),candidate=sum(r["candidate"] for r in rows),
                                gains=flips[0,1],regressions=flips[1,0])
    dest=BASE/f"verified_prefix_{len(results):03}.json"
    if not dest.is_file():
        write(dest,dict(utc=now(),evaluation_plan=p["identity_sha256"],is_partial=len(results)!=140,metrics=summary,
                        rows=results,source_sha256={**proofs,str(stereo.pairing.ANCHOR):sha(stereo.pairing.ANCHOR)}))
    print(dest,summary,flush=True)


if __name__=="__main__":
    run()
