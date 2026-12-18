"""Localize background-induced action errors among the native action readers."""

from argparse import ArgumentParser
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
from v376_spatial_band_causality.probe import packed, rms, with_current
from v377_temporal_background_transfer import probe as transfer


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
ARCHIVE = transfer.ARCHIVE
PARENT_RESULT = BASE.parent / "v378_state_conditioned_memory/staged_verified.json"
GROUPS = ("readers_0_1", "readers_2_3", "readers_4_5", "readers_6_7")


def group_masks(device):
    return torch.eye(4, device=device, dtype=torch.bool).repeat_interleave(2, dim=1).reshape(4, 8, 1, 1, 1)


def interventions(raw, clean, indices):
    a, b = packed(raw, indices), packed(clean, indices)
    mask = group_masks(a.device)
    delta = b - a
    amounts = torch.stack([rms(delta * active) for active in mask])
    common = amounts.min()
    assert float(common) > 0
    for i, name in enumerate(GROUPS):
        only = with_current(raw, torch.where(mask[i], b, a), indices)
        missing = with_current(raw, torch.where(mask[i], a, b), indices)
        equalized = with_current(raw, a + delta * mask[i] * (common / amounts[i]), indices)
        realised = float(rms(packed(equalized, indices) - a))
        yield name, only, missing, equalized, realised


def fixture():
    torch.set_num_threads(1)
    idx = POSITIONS.reshape(-1)
    base = [torch.zeros((1, 784, 2048), dtype=torch.bfloat16) for _ in range(8)]
    clean = [torch.full_like(value, float(j+1)) for j, value in enumerate(base)]
    doses = []
    for group, only, omit, matched, strength in interventions(base, clean, idx):
        selected = GROUPS.index(group) * 2
        doses.append(strength)
        for i in range(8):
            assert not torch.count_nonzero(only[i][:, 392:])
            assert not torch.count_nonzero(omit[i][:, 392:])
            assert not torch.count_nonzero(matched[i][:, 392:])
            assert bool(only[i][:, :392].any()) == (selected <= i < selected+2)
            assert bool(omit[i][:, :392].any()) != (selected <= i < selected+2)
    assert max(doses) / min(doses) < 1.005


def freeze():
    assert not PLAN.exists()
    stage = read(PARENT_RESULT)
    assert not stage["passes_staged_screen"]
    assert stage["optimizer_updates"] == stage["new_rollouts"] == 0
    fixture()
    old, raw = transfer.checked(), read(ARCHIVE)
    assert len(raw["rows"]) == 24 and len(old["groups"]) == 12
    fit = BASE.parent / f"v378_state_conditioned_memory/GPU_{stage['job']}/staged_completed.json"
    assert sha(fit) == stage["source_sha256"]
    files = (Path(__file__), BASE / "GPU.sbatch", BASE / "AUDIT.sbatch",
             transfer.PLAN, ARCHIVE, PARENT_RESULT, fit, *map(Path, raw["sources"]))
    p = dict(utc=now(), checkpoint=old["checkpoint"], pairs=old["groups"], reader_groups=GROUPS,
             scope="matched states from the exposed fixed development set",
             primary="second-grasp recovery with matched BF16 current intervention RMS; deletion from full restoration shows complement",
             new_rollouts=0, optimizer_updates=0, sources={str(f): sha(f) for f in files})
    p["identity_sha256"] = digest(p)
    write(PLAN, p)
    print("LOCKED_NATIVE_READER_GROUPS", p["identity_sha256"], flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert all(sha(f) == h for f, h in p["sources"].items())
    return p


def render(suite, tmp):
    checked()
    with patch.object(transfer, "BASE", BASE):
        transfer.render(suite, tmp)


def score(rt, out, plan, scratch):
    from v273_wrist_region_action_causality import diagnose as native
    from wrappers.models import CurrentObservation

    proof = read(ARCHIVE)
    for record, expected in proof["sources"].items():
        source = Path(record)
        assert sha(out / source.parent.name / source.name) == expected
    anchor = {r["case"]: r for r in proof["rows"]}
    settings = transfer.prior.old.starts.checked()["cases"]
    indices = POSITIONS.to("cuda").reshape(-1)
    rows = []
    for clean, variants in plan["pairs"].items():
        clean_mem = {}
        instruction = settings[clean]["actual"]["instruction"]
        for case in variants:
            assert instruction == settings[case]["actual"]["instruction"]
            comparison = anchor[case]
            with (np.load(Path(scratch) / f"{clean}.npz", allow_pickle=False) as a,
                  np.load(Path(scratch) / f"{case}.npz", allow_pickle=False) as b):
                for phase, reference in comparison["phases"].items():
                    for name, suite, bundle in ((clean, "clean", a), (case, "plus", b)):
                        receipt = read(out / suite / f"{name}.json")["frames"][phase]
                        assert receipt["exact_physics_hash"] == reference["physics"]
                        transfer.prior.geometry.check_arrays(bundle, phase, receipt)
                    left, right = (CurrentObservation(*(z[f"{phase}_{k}"] for k in ("image", "wrist", "pose")), instruction)
                                   for z in (a, b))
                    seed = reference["seed"]
                    known = reference["plans"]
                    if phase not in clean_mem:
                        clean_mem[phase] = native.memory(rt, left, seed)
                        np.testing.assert_array_equal(native.action(rt, left, seed, clean_mem[phase]), known["clean"])
                    raw = native.memory(rt, right, seed)
                    np.testing.assert_array_equal(native.action(rt, right, seed, raw), known["background"])
                    full = with_current(raw, packed(clean_mem[phase], indices), indices)
                    np.testing.assert_array_equal(native.action(rt, right, seed, full), known["current_both"])
                    plans, strengths = {}, {}
                    for key, only, omit, equalized, amount in interventions(raw, clean_mem[phase], indices):
                        plans[key] = {name: native.action(rt, right, seed, memory).tolist()
                                      for name, memory in (("only", only), ("missing", omit), ("equal_rms", equalized))}
                        strengths[key] = amount
                    rows.append(dict(case=case, clean=clean, phase=phase, task=comparison["task"],
                                     seed=seed, plans=plans, actual_equalized_rms=strengths))
        print("NATIVE_READER_DEPTH_ROWS", len(rows), flush=True)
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
    with TemporaryDirectory(prefix="researcher_reader_depth_", dir="/tmp") as scratch:
        for suite in ("clean", "plus"):
            subprocess.run([sys.executable, "-B", "-u", "-m", "v379_background_reader_depth.probe",
                            "render", suite, scratch], check=True)
        spec = gallery.checked()
        rt = native.restored(out, p, spec["source_checkpoint"], spec)
        stamp = FrozenCheckpointFingerprint()
        before = stamp(rt.model)
        assert before == spec["source_checkpoint"]["fingerprint"]
        rt.model.eval().requires_grad_(False)
        rows = score(rt, out, p, scratch)
        assert len(rows) == 48 and before == stamp(rt.model)
    write(out / "completed.json", dict(utc=now(), node=node["NodeList"], plan=p["identity_sha256"],
                                      frozen=True, optimizer_updates=0, new_rollouts=0, rows=rows))


def audit(job):
    slurm_done(job)
    p = checked()
    out = BASE / f"GPU_{job}/completed.json"
    result = read(out)
    assert result["frozen"] and result["plan"] == p["identity_sha256"]
    assert result["optimizer_updates"] == result["new_rollouts"] == 0
    anchor = {r["case"]: r for r in read(ARCHIVE)["rows"]}
    metrics = {}
    for phase in transfer.prior.PHASES:
        pairs = [r for r in result["rows"] if r["phase"] == phase]
        assert len(pairs) == len(anchor) == 24 and {r["case"] for r in pairs} == anchor.keys()
        deviations, ratios = [], []
        for row in pairs:
            ref = anchor[row["case"]]
            known = ref["phases"][phase]
            assert row["clean"] == ref["clean"] and row["task"] == ref["task"] and row["seed"] == known["seed"]
            target = known["plans"]["clean"]
            values = {t: transfer.first_four_error(known["plans"][t], target) for t in ("background", "current_both")}
            assert list(row["plans"]) == list(GROUPS)
            for group, arms in row["plans"].items():
                for name, actions in arms.items():
                    assert np.asarray(actions).shape == (8, 7) and np.isfinite(actions).all()
                    values[f"{group}_{name}"] = transfer.first_four_error(actions, target)
            dose = list(row["actual_equalized_rms"].values())
            ratios.append(max(dose)/min(dose))
            deviations.append((row, values))
        assert max(ratios) < 1.02
        metrics[phase] = dict(cases=len(pairs), max_equalized_actual_rms_ratio=max(ratios),
                              medians={k: float(np.median([v[k] for _, v in deviations])) for k in deviations[0][1]},
                              contrasts={group: dict(equal_rms=transfer.paired(deviations, f"{group}_equal_rms", "background"),
                                                    only=transfer.paired(deviations, f"{group}_only", "background"),
                                                    missing=transfer.paired(deviations, f"{group}_missing", "current_both"))
                                         for group in GROUPS})
    write(BASE / "verified.json", dict(utc=now(), job=job, plan=p["identity_sha256"], source_sha256=sha(out),
                                    metrics=metrics, new_rollouts=0, optimizer_updates=0))
    print(metrics, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "render", "run", "audit"))
    parser.add_argument("args", nargs="*")
    args = parser.parse_args()
    {"freeze":freeze, "render":render, "run":run, "audit":audit}[args.mode](*args.args)
