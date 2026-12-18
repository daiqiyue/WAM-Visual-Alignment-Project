"""Verify that the clean visual residual can supervise the native policy."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v280_release_action_alignment import qualify as native

from . import probe


PLAN = probe.BASE / "gradient_plan.json"
OUT = probe.BASE / "gradient_check"


def pack(state_fit, visual_fit):
    state_mean, state_scale, nuisance, state_coef = state_fit
    visual_mean, visual_scale, residual_mean, visual_coef = visual_fit
    adjusted = state_coef[:, :3] - (state_coef[:, 3:] / visual_scale) @ visual_coef
    return (np.r_[state_mean, nuisance[3:] + visual_mean], np.r_[state_scale, visual_scale],
            nuisance[:3] + residual_mean, np.concatenate((adjusted, visual_coef), axis=0))


def freeze():
    assert not PLAN.exists()
    native.fixture()
    cpu = (probe.BASE / "submission.txt").read_text().strip()
    slurm_done(cpu)
    evidence = probe.BASE / "verified.json"
    plan, outcome = read(probe.PLAN), read(evidence)
    assert outcome["plan"] == plan["identity_sha256"] and outcome["original_clean_only"]
    assert outcome["new_policy_updates"] == outcome["new_policy_rollouts"] == 0
    for cohort in ("standard", "terminal"):
        intervals = outcome["results"][cohort]["visual_residual_minus_reference_ci"]
        assert all(x[1] < 0 for x in intervals.values())
    archives = [read(Path(f)) for f in plan["archives"]]
    old_plan = probe.readout.checked()
    assert all(a["checkpoint"] == old_plan["source_checkpoint"]["receipt"]["sha256"] for a in archives)
    training = [[r for r in a["rows"] if r["window"]["split"] == "train"] for a in archives]
    train = training[0] + training[1]
    assert len(train) == 725
    fit = probe.estimator(*probe.design(train, "native"), probe.target(train), probe.groups(train))
    packed = pack(*fit)
    for archive in archives:
        rows = archive["rows"]
        reference = probe.predict_residual(rows, "native", fit)
        np.testing.assert_allclose(probe.readout.predict(probe.readout.features(rows, "native"), packed),
                                   reference, atol=1e-12, rtol=0)
    by_task = defaultdict(list)
    for row in train:
        by_task[row["window"]["task_index"]].append(row)
    terminal = {(r["window"]["episode_index"], r["window"]["frame"]) for r in training[1]}
    samples = []
    for task, options in sorted(by_task.items()):
        def ordering(row):
            w = row["window"]
            return ((w["episode_index"], w["frame"]) not in terminal, digest([287, task, w]))
        seen = set()
        for row in sorted(options, key=ordering):
            w = row["window"]
            if w["episode_index"] in seen:
                continue
            seen.add(w["episode_index"])
            y = probe.predict_residual([row], "native", fit)[0]
            samples.append(dict(window=w, design=probe.readout.parts(row)["proprio"].tolist(),
                                pooled_native=row["native"], true=row["target_m"], predicted=y.tolist()))
            if len(seen) == 2:
                break
        assert len(seen) == 2
    files = [Path(__file__), Path(native.__file__), Path(probe.__file__), probe.PLAN, evidence,
             *(Path(f) for f in plan["archives"]), probe.BASE / "GRADIENT_GPU.sbatch", probe.BASE / "GRADIENT_CPU.sbatch"]
    p = dict(utc=now(), original_clean_only=True, source_checkpoint=old_plan["source_checkpoint"],
             checkpoint_plan=old_plan["checkpoint_plan"], frozen_readout=[a.tolist() for a in packed],
             fit="cross-fitted conditional visual release residual, packed to an equivalent linear readout",
             train_count=len(train), probe_count=len(samples), samples=samples,
             beta_metres=native.BETA, original_actor_preserved=True, sources={str(f): sha(f) for f in files})
    p["identity_sha256"] = digest(p)
    OUT.mkdir(exist_ok=True)
    write(PLAN, p)
    print("RELEASE_VISUAL_RESIDUAL_GRADIENT_PLAN", p["identity_sha256"], len(samples), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "qualify", "audit"))
    parser.add_argument("job", nargs="?")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        with patch.multiple(native, BASE=OUT, PLAN=PLAN):
            if args.stage == "qualify":
                native.qualify()
            else:
                native.audit(args.job)
