"""Measure the clean visual residual on the existing matched native endpoint."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from v33.common import now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v229_wrist_depth_policy import prepare as matched
from v282_placement_policy import control_readback as common
from v287_release_visual_residual import probe

from . import production, verify


def run():
    entry = SimpleNamespace(checked=production.checked,OUT=production.OUT,validate=production.placement.validate)
    with patch.object(common,"production",entry):
        common.run()


def audit(job):
    slurm_done(job)
    plan = production.checked()
    receipt = read(production.OUT / f"Control_GPU_{job}/completed.json")
    assert receipt["original_clean_only"] and receipt["new_rollouts"] == receipt["optimizer_updates"] == 0
    assert receipt["plan"] == plan["identity_sha256"] and receipt["checkpoint"] == plan["control"]["receipt"]["sha256"]
    raw = Path(receipt["raw"])
    assert sha(raw) == receipt["raw_sha256"] and receipt["matched_actions"] == 142
    scored = read(raw)
    assert scored["action_windows"] == read(matched.NATIVE / "validation_15000.json")["action_windows"]
    anchor = probe.BASE / "verified.json"
    offline = read(anchor)
    ordered = [r for cohort in ("standard","terminal") for r in offline["rows"][cohort]]
    equivalent = []
    for a,b,label in zip(ordered,scored["placement"],plan["held_labels"],strict=True):
        assert a["window"] == b["window"] == label["window"]
        np.testing.assert_array_equal(np.asarray(label["target"],dtype=np.float32).astype(np.float64), b["target"])
        equivalent.append(dict(window=b["window"],target=b["target"],error_mm=a["errors_mm"]["cross_fitted_native"]))
    result = verify.compare_cohorts(dict(placement=equivalent),scored,plan["held_labels"])
    for cohort,value in result.items():
        np.testing.assert_allclose(offline["results"][cohort]["mae_mm"]["cross_fitted_native"],value["initial"],rtol=0,atol=1e-9)
    out = production.OUT / "matched_residual_release_15000.json"
    assert not out.exists()
    write(out,dict(utc=now(),plan=plan["identity_sha256"],checkpoint=receipt["checkpoint"],
                   matched_actions=142,comparisons=result,only_original_clean=True,new_policy_updates=0,
                   sources={str(f):sha(f) for f in (anchor,raw,production.PLAN)}))
    print(result,flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("run","audit"))
    cli.add_argument("job",nargs="?")
    args = cli.parse_args()
    run() if args.stage == "run" else audit(args.job)
