"""Independently verify fixed choices and summarize target accuracy by task."""

from collections import defaultdict
import sys

import numpy as np

from v33.common import now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import measure
from .diagnose import ARMS, BASE, checked


def scope(rows, camera):
    groups = defaultdict(list)
    for row in rows:
        g = row["views"][camera]
        if g["prior"]["clean_error_px"] is not None:
            groups[row["task"]].append(g)
    valid = [r for group in groups.values() for r in group]
    base = dict(pairs=len(rows), visible_pairs=len(valid), visible_tasks=len(groups),
                visible_clean_starts=len({r["paired_clean"] for r in rows if r["views"][camera]["prior"]["clean_error_px"] is not None}))
    if not groups:
        return base
    out = {}
    draws = np.random.default_rng(249).integers(0,len(groups),(10000,len(groups)))
    for arm in ARMS:
        metrics = ("clean_error_px", "background_error_px", "argmax_drift_px", "clean_margin", "background_margin", "score_rms")
        avg = {key:float(np.mean([np.mean([r[arm][key] for r in rows]) for rows in groups.values()])) for key in metrics}
        paired = np.array([np.mean([r[arm]["background_error_px"]-r[arm]["clean_error_px"] for r in rows]) for rows in groups.values()])
        comp = np.array([np.mean([r[arm]["background_error_px"]-r["prior_native"]["background_error_px"] for r in rows])
                         for rows in groups.values()])
        out[arm] = dict(task_balanced=avg, background_minus_clean_px_95=np.quantile(paired[draws].mean(1),(.025,.975)).tolist(),
                        background_minus_prior_native_px_95=np.quantile(comp[draws].mean(1),(.025,.975)).tolist(),
                        clean_hits=sum(r[arm]["clean_hit"] for r in valid), background_hits=sum(r[arm]["background_hit"] for r in valid))
    return dict(**base, metrics=out)


def verify(job):
    p = checked()
    slurm_done(job)
    source = BASE / f"GPU_{job}" / "completed.json"
    x = read(source)
    assert x["plan"] == p["identity_sha256"] and x["no_policy_rollouts"] and not x["plus_features_saved"]
    assert x["new_policy_updates"] == x["shared_writes"] == 0
    assert set(x["pairs"]) == set(p["pairs"])
    assert set(x["mask_proof"]) == set(x["exact_render_guards"]) == set(p["pairs"].values())
    for clean, checksum in x["exact_render_guards"].items():
        guard = source.with_name(f"render_guard_{clean}.json")
        assert sha(guard) == checksum
        g = read(guard)
        assert all(g["rgb"][k]["exact"] for k in measure.CAMERAS)
        assert g["expected"] == p["cases"][clean]["actual"]
        assert g["state"] == g["expected"]["post_warmup_simulator_state_sha256"] and g["proprio"] == g["expected"]["proprio_sha256"]
    for key,r in x["pairs"].items():
        match = p["pairs"][key]
        assert r["paired_clean"] == match and r["task"] == p["cases"][key]["task"]
        for view in measure.CAMERAS:
            metrics = r["views"][view]
            assert set(metrics) == set(ARMS)
            visible = x["mask_proof"][match][view]["support"] is not None
            assert all((v["clean_error_px"] is not None) == visible for v in metrics.values())
            assert metrics["prior"]["score_rms"] == 0 and metrics["prior"]["argmax_drift_px"] == 0
    outputs = {view:dict(all=scope(list(x["pairs"].values()),view),
                         archived_policy_failure=scope([r for k,r in x["pairs"].items() if not p["cases"][k]["background_success"]],view),
                         archived_policy_success=scope([r for k,r in x["pairs"].items() if p["cases"][k]["background_success"]],view))
               for view in measure.CAMERAS}
    result = BASE / "verified.json"
    assert not result.exists()
    write(result, dict(utc=now(),status="completed",plan=p["identity_sha256"],source_sha256=sha(source),
                       fitting_data="original clean train only", plus_scope="exposed background starts, diagnostic only",
                       new_policy_updates=0, new_rollouts=0, shared_writes=0, results=outputs, paired_cases=x["pairs"]))
    print({view:outputs[view]["all"] for view in measure.CAMERAS},flush=True)


if __name__ == "__main__":
    verify(sys.argv[1])
