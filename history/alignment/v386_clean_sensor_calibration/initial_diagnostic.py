"""Audit fixed archived starts after fitting, without changes to the calibrated rule."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from v33.common import now,sha,write
from . import filter,screen


ANCHOR = screen.BASE.parent / "v184_query_free_wrist_policy/development"


def observation(row):
    folder = Path(row["metadata"]).parent
    receipts = screen.read(folder/"canonical_start_guard.json")
    assert receipts["passed"] and sha(row["metadata"])==row["metadata_sha256"]
    p = folder/"first_current_before_guard.npz"
    with np.load(p,allow_pickle=False) as file:
        image = file["image"]
        text = str(file["instruction"].item())
        for key,array in (("image",image),("wrist",file["wrist_image"]),("proprio",file["proprio"])):
            assert sha256(array.tobytes()).hexdigest()==receipts["actual"][f"{key}_sha256"]
    assert text==receipts["actual"]["instruction"]
    return image,text,receipts["actual"],sha(p)


def run():
    cv2.setNumThreads(1)
    bank = screen.train_atlas()
    files = [ANCHOR/f"verified_shard{i}.json" for i in range(7)]
    rows = [row for p in files for row in screen.read(p)["rows"]]
    assert len(rows)==140 and len({r["case_id"] for r in rows})==140
    clean = {(r["task_index"],r["init_state_id"]):observation(r) for r in rows if r["suite"]=="clean"}
    assert len(clean)==20
    evidence = defaultdict(list)
    for row in rows:
        key = (row["task_index"],row["init_state_id"])
        image,text,guard,h = clean[key] if row["suite"]=="clean" else observation(row)
        target,_,clean_guard,clean_hash = clean[key]
        candidate,trace = filter.correct(image,*bank[text])
        matched = all(guard[k]==clean_guard[k] for k in ("post_warmup_simulator_state_sha256","proprio_sha256","instruction"))
        def error(x):
            return float(np.sqrt(np.mean((x.astype(float)-target)**2)))
        result = dict(case=row["case_id"],active=trace["active"],changed_pixels=trace["pixels"],
                      evidence_hash=h,comparison_clean_hash=clean_hash,matched_state=matched,
                      noise_statistic=trace["score"],original_error=error(image) if matched else None,
                      candidate_error=error(candidate) if matched else None)
        evidence[row["category"]].append(result)
    def summary(rows):
        same = [x for x in rows if x["matched_state"]]
        return dict(examples=len(rows),changed=sum(r["changed_pixels"]>0 for r in rows),
                    active_continuous=sum(r["active"][0] for r in rows),active_isolated=sum(r["active"][1] for r in rows),
                    matched=len(same),median_original_rmse=float(np.median([r["original_error"] for r in same])) if same else None,
                    median_candidate_rmse=float(np.median([r["candidate_error"] for r in same])) if same else None,
                    improved=sum(r["candidate_error"]<r["original_error"] for r in same))
    target = screen.BASE/"fixed_start_diagnostic.json"
    assert not target.exists()
    results = {k:summary(rows) for k,rows in evidence.items()}
    write(target,dict(utc=now(),scope="fixed archived starts; diagnostic after calibration; no rollout scores used",
                      fit_sha256=sha(screen.artifact()),sources={str(p):sha(p) for p in files},
                      results=results,rows=dict(evidence),optimizer_updates=0,new_rollouts=0))
    print(results,flush=True)


if __name__=="__main__":
    run()
