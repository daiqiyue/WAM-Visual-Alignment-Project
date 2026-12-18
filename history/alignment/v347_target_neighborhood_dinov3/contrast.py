"""Repeat the exact clean mask comparison for the DINOv3 capped checkpoint."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v333_dinov3_spatial_edges import experiment as teacher
from v338_dinov3_spatial_gradient_cap import experiment as capped
from v346_target_neighborhood_alignment import probe


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
V3_TRAIN = capped.BASE / "GPU_7233490_full"
V2_CHECK = probe.BASE / "verified.json"
V2_RUN = probe.BASE / "GPU_7234190/completed.json"
V2_PLAN = probe.PLAN


def freeze():
    slurm_done("7234191")
    old = probe.checked()
    proof = read(V2_CHECK)
    assert proof["plan"] == old["identity_sha256"] and proof["source_sha256"] == sha(V2_RUN)
    snapshot = capped.BASE / "verified_stage_12500.json"
    checked = read(snapshot)
    receipt_path = V3_TRAIN / "checkpoint_12500_receipt.json"
    receipt = read(receipt_path)
    p = read(capped.PLAN)
    assert checked["plan"] == p["identity_sha256"] and checked["job"] == "7233490"
    assert checked["confirmed_updates"] == 2500 and checked["model_fit_original_clean_only"]
    assert all(sha(f) == h for f, h in checked["evidence"].items())
    assert sha(receipt["path"]) == receipt["sha256"] == checked["checkpoint"]
    assert old["start_checkpoint"] == p["checkpoint"]
    files = (Path(__file__), BASE / "GPU.sbatch", BASE / "CPU.sbatch", V2_PLAN, V2_CHECK, V2_RUN,
             Path(teacher.__file__), capped.PLAN, snapshot, receipt_path, V3_TRAIN / "weight.json",
             teacher.probe.DINO3 / "model.safetensors", teacher.probe.DINO3 / "config.json")
    new = {k: v for k, v in old.items() if k not in ("identity_sha256", "utc", "source_sha256")}
    new.update(utc=now(), cap_receipt=receipt, cap_weight=read(V3_TRAIN / "weight.json")["weight"],
               teacher="DINOv3", paired_dinov2_plan=old["identity_sha256"],
               source_sha256={**old["source_sha256"], **{str(f): sha(f) for f in files}})
    new["identity_sha256"] = digest(new)
    assert not PLAN.exists()
    write(PLAN, new)


def relative_by_episode(raw):
    start, stop = [raw["stages"][k] for k in probe.STAGES]
    groups = defaultdict(list)
    for a, b in zip(start, stop, strict=True):
        assert a["window"] == b["window"] and a["key"] == b["key"]
        if a["window"]["split"] == "validation":
            names = (probe.TARGET, probe.CONTROL)
            groups[a["window"]["episode_index"]].append([[row["spatial"][name] for name in names] for row in (a, b)])
    values = np.stack([np.array(rows).mean(0) for rows in groups.values()])
    assert values.shape == (48, 2, 2, 2) and np.isfinite(values).all() and (values[:, 0] > 0).all()
    return list(groups), 100 * (1 - values[:, 1] / values[:, 0])


def audit(job):
    probe.audit(job)
    v3_path = BASE / f"GPU_{job}/completed.json"
    v2 = read(V2_RUN)
    v3 = read(v3_path)
    for step in probe.STAGES:
        assert [r["window"] for r in v2["stages"][step]] == [r["window"] for r in v3["stages"][step]]
    a, v2_reduction = relative_by_episode(v2)
    b, v3_reduction = relative_by_episode(v3)
    assert a == b
    advance = v3_reduction - v2_reduction
    draw = np.random.default_rng(347).integers(len(a), size=(10000, len(a)))
    interval = np.quantile(advance[draw].mean(axis=1), [0.025, 0.975], axis=0).transpose(1, 2, 0)
    result = dict(utc=now(), original_clean_only=True, frozen_diagnostics_only=True,
                  matched_held_demos=len(a), region_order=[probe.TARGET, probe.CONTROL], view_order=list(probe.VIEWS),
                  per_episode_relative_error_reduction_pct=dict(dinov2=v2_reduction.mean(0).tolist(),
                        dinov3=v3_reduction.mean(0).tolist()),
                  dinov3_minus_dinov2_pp=advance.mean(0).tolist(), paired_95pp=interval.tolist(),
                  source_sha256={str(f): sha(f) for f in (PLAN, V2_CHECK, V2_RUN, v3_path, BASE / "verified.json")})
    path = BASE / "teacher_contrast.json"
    assert not path.exists()
    write(path, result)
    print("NEIGHBORHOOD_RELATIVE_COMPARISON", result["per_episode_relative_error_reduction_pct"], flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "audit"))
    cli.add_argument("job", nargs="?")
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        with (patch.multiple(probe, BASE=BASE, PLAN=PLAN),
              patch.object(probe.capped, "PLAN", capped.PLAN),
              patch.object(probe.train, "teacher_model", teacher.teacher)):
            audit(args.job) if args.stage == "audit" else probe.run()
