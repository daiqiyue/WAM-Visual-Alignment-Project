"""Check the real matched prefix and first wrist gradient without changing the run."""

import math

import numpy as np

from v33.common import now, sha, write
from v216_contact_direct.live_readback import json_lines
from v227_clean_metric_geometry.depth import read

from .prepare import NATIVE, OUT, START, checked


def run():
    plan = checked()
    job = read(OUT/"submission.json")["training_job"]
    out = OUT/f"GPU_{job}"
    start = out/f"validation_{START}.json"
    calibration = out/"calibration.json"
    validation = read(start)
    assert validation["action_windows"]==read(NATIVE/"initial.json")["action_windows"]
    assert len(validation["action_windows"])==142
    assert sum(len(x["target"]) for x in validation["wrist_depth"])==1371
    cal = read(calibration)
    measured = np.array([x["ratio"] for x in cal["examples"]])
    assert len(measured)==10 and np.isfinite(measured).all() and (measured>0).all()
    median, p95 = np.percentile(measured,[50,95])
    scale = float(cal["coefficient"])
    assert cal["estimated_on_actual_10k_anchor"] and cal["original_clean_train_only"]
    assert math.isclose(scale,min(.10/median,.30/p95),rel_tol=1e-12)
    with (out/"updates.jsonl").open("r") as stream:
        import json
        lines = [json.loads(next(stream)) for _ in range(4)]
    native_updates = json_lines(NATIVE/"updates.jsonl")[:3]
    keys = ("step","key","action","video")
    assert all(all(a[k]==b[k] for k in keys) and a["depth"] is None
               for a,b in zip(lines[:3],native_updates,strict=True))
    first = lines[-1]
    spec = plan["schedule"][3]
    assert first["step"]==START+4 and first["key"]==spec["key"] and spec["wrist"] is not None
    assert first["direct_wrist_tiles"]>0 and first["weighted_depth_gradient"]>0
    assert math.isfinite(first["depth"]) and math.isfinite(first["weighted_depth_gradient"])
    result = OUT/f"verified_start_{job}.json"
    assert not result.exists()
    write(result,dict(utc=now(),job=job,training_plan=plan["identity_sha256"],
                      initial_validation_sha256=sha(start),calibration_sha256=sha(calibration),
                      exact_initial_validation_windows=142,exact_prefix_updates=3,
                      first_auxiliary=first,calibration_weight=scale,
                      scaled_median_ratio=float(scale*median),scaled_p95_ratio=float(scale*p95),
                      completed_end_to_end_training=False))
    print(result,first,"weight",scale,flush=True)


if __name__ == "__main__":
    run()
