"""Compare frozen policies on already measured, identical grasp states."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v375_current_spatial_envelope import spatial
from v376_spatial_band_causality import probe as bands
from v377_temporal_background_transfer import probe as transfer

from . import condition, screen


BASE = screen.BASE
PLAN = BASE / "staged_plan.json"
ARCHIVE = transfer.ARCHIVE
BAND_AUDIT = bands.BASE / "verified.json"
TRANSFER_AUDIT = transfer.BASE / "verified.json"
ARMS = screen.METHODS + ("same_state",)


def freeze():
    assert not PLAN.exists()
    clean = read(BASE / "verified.json")
    earlier = transfer.checked()
    assert clean["plan"] == screen.checked()["identity_sha256"]
    assert clean["passes_clean_action"] and clean["fit_original_clean_only"]
    assert clean["plus_inputs"] == clean["optimizer_updates"] == 0
    assert sha(clean["fit"]) == clean["fit_sha256"] and clean["radius_gain"] > 0
    files = (Path(__file__), BASE / "STAGE.sbatch", BASE / "STAGE_AUDIT.sbatch",
             BASE / "verified.json", Path(clean["fit"]), transfer.PLAN, ARCHIVE, TRANSFER_AUDIT, archived_band_result())
    p = dict(utc=now(), checkpoint=earlier["checkpoint"], fit=clean["fit"], fit_sha256=clean["fit_sha256"],
             groups=earlier["groups"], scope="previously exposed matched development only",
             primary="second grasp, task-equal first-four translation RMS reduction relative to native and static",
             stage_decision=dict(min_second_relative_gain=.1, max_first_relative_degradation=.02),
             optimizer_updates=0, new_rollouts=0, sources={str(f): sha(f) for f in files})
    p["identity_sha256"] = digest(p)
    write(PLAN, p)
    print("LOCKED_STATE_MATCHED_ACTION_SCREEN", p["identity_sha256"], flush=True)


def archived_band_result():
    job = read(BAND_AUDIT)["sources"]
    candidates = [Path(p) for p in job if read(p)["mode"] == "staged"]
    assert len(candidates) == 1 and sha(candidates[0]) == job[str(candidates[0])]
    return candidates[0]


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert all(sha(f) == h for f, h in p["sources"].items())
    return p


def render(suite, tmp):
    checked()
    with patch.object(transfer, "BASE", BASE):
        transfer.render(suite, tmp)


def score(rt, plan, out, tmp):
    from v273_wrist_region_action_causality import diagnose as native
    from wrappers.models import CurrentObservation

    hard_reference = read(ARCHIVE)
    for file, h in hard_reference["sources"].items():
        p = Path(file)
        assert sha(out / p.parent.name / p.name) == h
    previous = {r["case"]: r for r in hard_reference["rows"]}
    static_record = {(r["case"], r["phase"]): r for r in read(archived_band_result())["rows"]}
    settings = transfer.prior.old.starts.checked()["cases"]
    basis, bank, static = spatial.basis("cuda"), condition.load(plan["fit"], "cuda"), screen.static_bank("cuda")
    rows = []
    for clean, matched in plan["groups"].items():
        instruction = settings[clean]["actual"]["instruction"]
        clean_coefficients = {}
        with np.load(Path(tmp) / f"{clean}.npz", allow_pickle=False) as data:
            anchors = previous[matched[0]]["phases"]
            for phase, anchor in anchors.items():
                receipt = read(out / "clean" / f"{clean}.json")["frames"][phase]
                transfer.prior.geometry.check_arrays(data, phase, receipt)
                assert receipt["exact_physics_hash"] == anchor["physics"]
                current = CurrentObservation(*(data[f"{phase}_{k}"] for k in ("image", "wrist", "pose")), instruction)
                memory = native.memory(rt, current, anchor["seed"])
                np.testing.assert_array_equal(native.action(rt, current, anchor["seed"], memory), anchor["plans"]["clean"])
                clean_coefficients[phase] = spatial.project(memory, basis)
        for case in matched:
            assert instruction == settings[case]["actual"]["instruction"]
            with np.load(Path(tmp) / f"{case}.npz", allow_pickle=False) as data:
                for phase, reference in previous[case]["phases"].items():
                    receipt = read(out / "plus" / f"{case}.json")["frames"][phase]
                    assert receipt["exact_physics_hash"] == reference["physics"]
                    transfer.prior.geometry.check_arrays(data, phase, receipt)
                    current = CurrentObservation(*(data[f"{phase}_{k}"] for k in ("image", "wrist", "pose")), instruction)
                    seed = reference["seed"]
                    original = native.memory(rt, current, seed)
                    raw = native.action(rt, current, seed, original)
                    np.testing.assert_array_equal(raw, reference["plans"]["background"])
                    fixed, fixes = spatial.bounded(original, basis, static[instruction])
                    coeff = spatial.project(original, basis)
                    dynamic, edits, _, dist, support = condition.apply(original, basis, bank[instruction], current.proprio, coeff)
                    fixed_action = native.action(rt, current, seed, fixed) if fixes else raw
                    dynamic_action = native.action(rt, current, seed, dynamic) if edits else raw
                    actual = [raw.tolist(), fixed_action.tolist(), dynamic_action.tolist(), reference["plans"]["current_both"]]
                    target = reference["plans"]["clean"]
                    errors = {k: transfer.first_four_error(a, target) for k, a in zip(ARMS, actual, strict=True)}
                    earlier = static_record[case,phase]
                    assert fixes == earlier["applied_layer_views"]
                    np.testing.assert_allclose(errors["static"], earlier["errors"]["actual_envelope"], atol=1e-9, rtol=2e-6)
                    before = clean_coefficients[phase]
                    residuals = [float(bands.rms(c - before)) for c in (coeff,
                                 spatial.project(fixed, basis) if fixes else coeff,
                                 spatial.project(dynamic, basis) if edits else coeff)]
                    rows.append(dict(case=case, phase=phase, task=previous[case]["task"], clean=clean,
                                     errors=errors, actions=actual, state_distance=dist, state_supported=support,
                                     static_edits=fixes, dynamic_edits=edits, lowband_residual=residuals))
        print("STATE_CONDITIONED_MATCHED_STATES", len(rows), flush=True)
    return rows


@torch.no_grad()
def run():
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    with TemporaryDirectory(prefix="researcher_state_conditioned_", dir="/tmp") as tmp:
        for suite in ("clean", "plus"):
            subprocess.run([sys.executable, "-B", "-u", "-m", "v378_state_conditioned_memory.staged",
                            "render", suite, tmp], check=True)
        spec = gallery.checked()
        rt = native.restored(out, p, spec["source_checkpoint"], spec)
        stamp = FrozenCheckpointFingerprint()
        before = stamp(rt.model)
        assert before == spec["source_checkpoint"]["fingerprint"]
        rt.model.eval().requires_grad_(False)
        scored = score(rt, p, out, tmp)
        assert len(scored) == 48 and stamp(rt.model) == before
    write(out / "staged_completed.json", dict(plan=p["identity_sha256"], rows=scored, utc=now(),
                                              node=node["NodeList"], frozen=True, optimizer_updates=0, new_rollouts=0))


def audit(job):
    slurm_done(job)
    p = checked()
    path = BASE / f"GPU_{job}/staged_completed.json"
    raw = read(path)
    assert raw["plan"] == p["identity_sha256"] and raw["frozen"]
    assert raw["optimizer_updates"] == raw["new_rollouts"] == 0
    locked = {c for group in p["groups"].values() for c in group}
    anchors = {r["case"]: r for r in read(ARCHIVE)["rows"]}
    metrics = {}
    for phase in transfer.prior.PHASES:
        rows = [r for r in raw["rows"] if r["phase"] == phase]
        assert len(rows) == len(locked) and {r["case"] for r in rows} == locked
        summary = defaultdict(list)
        for r in rows:
            anchor = anchors[r["case"]]
            assert r["task"] == anchor["task"] and r["clean"] == anchor["clean"]
            known = anchor["phases"][phase]["plans"]
            assert r["actions"][0] == known["background"] and r["actions"][3] == known["current_both"]
            diff = [transfer.first_four_error(a, known["clean"]) for a in r["actions"]]
            np.testing.assert_allclose(diff, list(r["errors"].values()), atol=0, rtol=0)
            summary[r["task"]].append(diff)
        task = np.array([np.mean(v, axis=0) for v in summary.values()])
        contrasts = {other: transfer.paired([(r, r["errors"]) for r in rows], "state_conditioned", other)
                     for other in ("native", "static")}
        residuals = np.array([r["lowband_residual"] for r in rows])
        assert residuals.shape == (len(locked), 3) and np.isfinite(residuals).all()
        metrics[phase] = dict(task_equal=dict(zip(ARMS, task.mean(0).tolist(), strict=True)),
                              task_paired=contrasts, cases=len(rows),
                              median_fraction_original_lowband_gap=dict(zip(screen.METHODS,
                                  np.median(residuals/residuals[:, :1], axis=0).tolist(), strict=True)),
                              supported=sum(r["state_supported"] for r in rows),
                              edited=sum(r["dynamic_edits"]>0 for r in rows))
    a, b = (metrics[k]["task_equal"] for k in transfer.prior.PHASES)
    rule = p["stage_decision"]
    pass_stage = bool(a["state_conditioned"] <= a["native"] * (1 + rule["max_first_relative_degradation"])
                      and b["state_conditioned"] <= b["native"] * (1 - rule["min_second_relative_gain"])
                      and b["state_conditioned"] < b["static"])
    results = dict(utc=now(), job=job, metrics=metrics, passes_staged_screen=pass_stage,
                   plan=p["identity_sha256"], source_sha256=sha(path), optimizer_updates=0, new_rollouts=0)
    write(BASE / "staged_verified.json", results)
    print(results, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "render", "run", "audit"))
    parser.add_argument("args", nargs="*")
    parsed = parser.parse_args()
    {"freeze": freeze, "render": render, "run": run, "audit": audit}[parsed.mode](*parsed.args)
