"""Summarize the actual current-wrist surface-height gradient qualification."""

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read

from .qualify import BASE, PLAN


def run():
    job = read(BASE/"submission.json")["gradient"]
    slurm_done(job)
    plan = read(PLAN)
    assert plan["identity_sha256"]==digest({k:v for k,v in plan.items() if k!="identity_sha256"})
    assert all(sha(p)==hash_value for p,hash_value in plan["source_sha256"].items())
    path = BASE/f"GPU_{job}"/"completed.json"
    proof = read(path)
    assert proof["plan"]==plan["identity_sha256"] and proof["job"]==job
    assert proof["checkpoint_sha256"]==plan["checkpoint_sha256"] and proof["weights_unchanged"]
    assert proof["original_clean_only"] and proof["policy_updates"]==proof["new_rollouts"]==proof["shared_writes"]==0
    ratios,angles = [],[]
    for observed,expected in zip(proof["examples"],plan["train_examples"],strict=True):
        assert observed["window"]==expected["window"] and observed["view"]==expected["view"]==1
        assert observed["pairs"]==len(expected["rows"])
        assert 0<observed["direct_current_tiles"]<=len({i for row in expected["rows"] for i in row["pair"]})
        assert observed["cache_error"]<=2e-4
        grad = observed["video_lora"]
        assert min(grad["native_norm"],grad["depth_norm"])>0
        ratios.append(grad["depth_norm"]/grad["native_norm"])
        angles.append(grad["cosine"])
    assert len(ratios)==10 and np.isfinite(ratios).all() and np.isfinite(angles).all()
    median, upper = np.percentile(ratios,[50,95])
    out = BASE/"verified_gradient.json"
    assert not out.exists()
    write(out,dict(utc=now(),job=job,source_sha256=sha(path),checkpoint_sha256=plan["checkpoint_sha256"],
                   plan_sha256=sha(PLAN),original_clean_only=True,verified_cases=len(ratios),current_wrist_direct_only=True,
                   target_units="metres",nonzero_video_lora_gradients=len(ratios),unscaled_gradient_median_ratio=float(median),
                   unscaled_gradient_p95_ratio=float(upper),auxiliary_action_cosine_median=float(np.median(angles)),
                   starting_point_only_scale=float(min(.1/median,.3/upper)),policy_updates=0,scored_rollouts=0))
    print(out,"examples",len(ratios),"median ratio",float(median),"p95",float(upper),flush=True)


if __name__ == "__main__":
    run()
