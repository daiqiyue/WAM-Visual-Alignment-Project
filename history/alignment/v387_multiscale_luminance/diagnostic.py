"""Audit locked multiscale thresholds on fixed, already-exposed starting observations."""

from collections import defaultdict

import cv2
import numpy as np

from v33.common import now,sha,write
from v386_clean_sensor_calibration.initial_diagnostic import ANCHOR,observation
from . import filter,screen


def run():
    cv2.setNumThreads(1)
    bank = screen.train_atlas()
    files = [ANCHOR/f"verified_shard{i}.json" for i in range(7)]
    rows = [r for path in files for r in screen.read(path)["rows"]]
    assert len(rows)==140 and len({r["case_id"] for r in rows})==140
    clean = {(r["task_index"],r["init_state_id"]):observation(r) for r in rows if r["suite"]=="clean"}
    assert len(clean)==20
    results = defaultdict(list)
    for row in rows:
        case = row["case_id"]
        pair = clean[(row["task_index"],row["init_state_id"])]
        image,text,state,raw_hash = pair if row["suite"]=="clean" else observation(row)
        target,_,target_state,target_hash = pair
        match = all(state[k]==target_state[k] for k in ("post_warmup_simulator_state_sha256","proprio_sha256","instruction"))
        candidate,trace = filter.correct(image,*bank[text])
        assert np.array_equal(np.diff(candidate.astype(np.int16),axis=-1),np.diff(image.astype(np.int16),axis=-1))
        def error(x):
            return float(np.sqrt(np.mean((x.astype(float)-target)**2)))
        results[row["category"]].append(dict(case=case,matched_state=match,trace=trace,source_hash=raw_hash,
                                             target_hash=target_hash,original=error(image) if match else None,
                                             candidate=error(candidate) if match else None))
    summary = {}
    for category,rows in results.items():
        same = [r for r in rows if r["matched_state"]]
        summary[category] = dict(cases=len(rows),corrected=sum(r["trace"]["pixels"]>0 for r in rows),
                                 band_active_counts=np.sum([r["trace"]["active"] for r in rows],axis=0).tolist(),
                                 matched=len(same),closer=sum(r["candidate"]<r["original"] for r in same),
                                 original_rmse_median=float(np.median([r["original"] for r in same])) if same else None,
                                 corrected_rmse_median=float(np.median([r["candidate"] for r in same])) if same else None)
    out = screen.BASE/"initial_diagnostic.json"; assert not out.exists()
    write(out,dict(utc=now(),scope="fixed exposed archives after clean-only fitting, no success outcomes used",
                   source_sha256={str(path):sha(path) for path in files},fit_sha256=sha(screen.artifact()),
                   summary=summary,observations=dict(results),new_rollout_scores=0,optimizer_updates=0))
    print(summary,flush=True)


if __name__=="__main__":
    run()
