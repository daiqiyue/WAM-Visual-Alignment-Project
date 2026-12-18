"""Screen fine-detail feature correction at physically paired grasp stages."""

from argparse import ArgumentParser
import json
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
from v375_current_spatial_envelope.spatial import POSITIONS
from v376_spatial_band_causality.probe import packed, with_current
from v377_temporal_background_transfer import probe as transfer
from v378_state_conditioned_memory import condition
from v380_multiband_state_memory.operators import basis

from . import operators, screen


BASE = screen.BASE
PLAN = BASE / "stage_plan.json"
VARIANTS = ("pose_only", "detail_only", "pose_and_detail", "diagnostic_clean_detail_in_span", "diagnostic_clean_all_detail")


def lock():
    prior, fit = transfer.checked(), read(BASE / "verified.json")
    assert fit["plan"] == screen.checked()["identity_sha256"]
    assert fit["frozen"] and fit["optimizer_updates"] == fit["plus_inputs"] == 0
    assert sha(fit["fit"]) == fit["fit_sha256"]
    anchor = read(transfer.ARCHIVE)
    assert len(anchor["rows"]) == 24
    files = (Path(__file__), screen.PLAN, Path(operators.__file__), BASE / "verified.json", BASE / "GPU_STAGE.sbatch",
             transfer.PLAN, transfer.ARCHIVE, *map(Path, anchor["sources"]))
    plan = dict(utc=now(), checkpoint=prior["checkpoint"], pairs=prior["groups"], clean_qualified=fit["qualified"],
                bank=fit["fit"], bank_sha256=fit["fit_sha256"], arms=VARIANTS,
                limits=dict(second_gain_fraction=.1, first_max_ratio=1.02), optimizer_updates=0, new_rollouts=0,
                archive_use="exposed development diagnostics only; references never supplied to deployed condition",
                sources={str(path):sha(path) for path in files})
    plan["identity_sha256"] = digest(plan)
    with PLAN.open("x") as handle:
        json.dump(plan, handle, indent=2)
        handle.write("\n")
    return plan


def checked():
    plan = read(PLAN)
    assert digest({k:v for k,v in plan.items() if k != "identity_sha256"}) == plan["identity_sha256"]
    assert all(sha(path)==value for path,value in plan["sources"].items())
    return plan


def render(suite, scratch):
    checked()
    with patch.object(transfer, "BASE", BASE):
        transfer.render(suite, scratch)


def score(rt, out, plan, scratch):
    from v273_wrist_region_action_causality import diagnose as native
    from wrappers.models import CurrentObservation

    proof = read(transfer.ARCHIVE)
    for file, expected in proof["sources"].items():
        path = Path(file)
        assert sha(out / path.parent.name / path.name) == expected
    anchor = {row["case"]: row for row in proof["rows"]}
    cases = transfer.prior.old.starts.checked()["cases"]
    modes, indices = basis("cuda"), POSITIONS.cuda().reshape(-1)
    assert sha(plan["bank"]) == plan["bank_sha256"]
    detail, axes = screen.asset(plan["bank"], "cuda")
    source = screen.checked()
    assert sha(source["pose_bank"]) == source["pose_sha256"]
    pose = condition.load(source["pose_bank"], "cuda")
    rows = []
    for clean, variants in plan["pairs"].items():
        clean_memory = {}
        instruction = cases[clean]["actual"]["instruction"]
        for case in variants:
            assert cases[case]["actual"]["instruction"] == instruction
            comparison = anchor[case]
            with (np.load(Path(scratch)/f"{clean}.npz", allow_pickle=False) as a,
                  np.load(Path(scratch)/f"{case}.npz", allow_pickle=False) as b):
                for phase, reference in comparison["phases"].items():
                    for name, suite, values in ((clean, "clean", a), (case, "plus", b)):
                        receipt = read(out / suite / f"{name}.json")["frames"][phase]
                        assert receipt["exact_physics_hash"] == reference["physics"]
                        transfer.prior.geometry.check_arrays(values, phase, receipt)
                    left, right = (CurrentObservation(*(z[f"{phase}_{key}"] for key in ("image", "wrist", "pose")), instruction)
                                   for z in (a,b))
                    seed, known = reference["seed"], reference["plans"]
                    if phase not in clean_memory:
                        clean_memory[phase] = native.memory(rt, left, seed)
                        np.testing.assert_array_equal(native.action(rt, left, seed, clean_memory[phase]), known["clean"])
                    actual = native.memory(rt, right, seed)
                    np.testing.assert_array_equal(native.action(rt, right, seed, actual), known["background"])
                    clean_current = packed(clean_memory[phase], indices)
                    full = with_current(actual, clean_current, indices)
                    np.testing.assert_array_equal(native.action(rt, right, seed, full), known["current_both"])
                    arms, support = screen.variants(actual, right, modes, indices, pose[instruction], detail[instruction], axes)
                    arms.pop("native")
                    clean_detail = operators.highpass(clean_current - packed(actual, indices), modes)
                    span = clean_detail @ axes
                    arms["diagnostic_clean_detail_in_span"] = operators.apply(arms["pose_only"], span, indices, axes)
                    arms["diagnostic_clean_all_detail"] = with_current(arms["pose_only"], packed(arms["pose_only"], indices) + clean_detail, indices)
                    span_fraction = float(span.square().sum()/clean_detail.square().sum().clamp_min(1e-8))
                    actions = {key: native.action(rt, right, seed, mem).tolist() for key,mem in arms.items()}
                    rows.append(dict(case=case, clean=clean, phase=phase, task=comparison["task"], seed=seed,
                                     plans=actions, support=support, cleaned_span_energy_fraction=span_fraction))
    assert len(rows) == 48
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
    plan = lock()
    if not plan["clean_qualified"]:
        write(BASE / "stage_not_run.json", dict(reason="fixed clean action limit failed", plan=plan["identity_sha256"]))
        return
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    with TemporaryDirectory(prefix="researcher_patch_detail_", dir="/tmp") as scratch:
        for suite in ("clean", "plus"):
            subprocess.run([sys.executable,"-B","-u","-m","v384_patch_detail_alignment.stage","render",suite,scratch], check=True)
        spec = gallery.checked()
        rt = native.restored(out, plan, spec["source_checkpoint"], spec)
        stamp = FrozenCheckpointFingerprint()
        before = stamp(rt.model)
        assert before == spec["source_checkpoint"]["fingerprint"]
        rt.model.eval().requires_grad_(False)
        rows = score(rt, out, plan, scratch)
        assert before == stamp(rt.model)
    write(out/"completed_stage.json", dict(utc=now(), node=node["NodeList"], plan=plan["identity_sha256"], frozen=True,
                                          rows=rows, optimizer_updates=0, new_rollouts=0))


def audit(job):
    slurm_done(job)
    plan = checked()
    if (BASE/"stage_not_run.json").is_file():
        assert not plan["clean_qualified"]
        return
    source = BASE/f"GPU_{job}/completed_stage.json"
    raw = read(source)
    assert raw["plan"] == plan["identity_sha256"] and raw["frozen"]
    assert raw["optimizer_updates"] == raw["new_rollouts"] == 0
    anchor = {row["case"]: row for row in read(transfer.ARCHIVE)["rows"]}
    score_by_phase = {}
    for phase in transfer.prior.PHASES:
        errors = []
        sample = [row for row in raw["rows"] if row["phase"] == phase]
        assert len(sample) == 24 and {row["case"] for row in sample} == anchor.keys()
        for r in sample:
            known = anchor[r["case"]]["phases"][phase]
            assert known["seed"] == r["seed"] and anchor[r["case"]]["task"] == r["task"]
            assert set(r["plans"]) == set(VARIANTS)
            controls = {k: known["plans"][k] for k in ("background", "current_both")}
            arms = {**controls, **r["plans"]}
            assert all(np.asarray(v).shape==(8,7) and np.isfinite(v).all() for v in arms.values())
            errors.append((r, {k:transfer.first_four_error(v, known["plans"]["clean"]) for k,v in arms.items()}))
        values = {k:float(np.mean([np.mean([e[k] for r,e in errors if r["task"]==t])
                                  for t in sorted({r["task"] for r,_ in errors})])) for k in errors[0][1]}
        score_by_phase[phase] = dict(cases=len(errors), task_equal_mean_rms=values,
                                      median_clean_detail_energy_in_learned_span=float(np.median([r["cleaned_span_energy_fraction"] for r in sample])),
                                      active_cases=sum(r["support"]["active_tiles"]>0 for r in sample),
                                      differences={k:transfer.paired(errors,k,"pose_only") for k in VARIANTS if k!="pose_only"})
    first, second = [score_by_phase[phase]["task_equal_mean_rms"] for phase in ("first", "second")]
    limits = plan["limits"]
    qualified = (first["pose_and_detail"] <= limits["first_max_ratio"]*first["pose_only"] and
                 second["pose_and_detail"] <= (1-limits["second_gain_fraction"])*second["pose_only"])
    write(BASE/"stage_verified.json", dict(utc=now(), job=job, plan=plan["identity_sha256"], metrics=score_by_phase,
                                           source_sha256=sha(source), qualified_for_direct_dev=qualified,
                                           optimizer_updates=0, new_rollouts=0))
    print(score_by_phase, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("render","run","audit"))
    cli.add_argument("args", nargs="*")
    args = cli.parse_args()
    {"render":render, "run":run, "audit":audit}[args.mode](*args.args)
