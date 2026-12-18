"""Separate per-view channel offsets from spatially varying drift at the actual action readers."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v325_temporal_background_causality import slots


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
ORIGINAL = slots.BASE / "verified.json"
VIEWS = ("current_external", "current_wrist")
MODES = ("mean_both", "spatial_both", "mean_external", "mean_wrist")


def freeze():
    source = slots.checked()
    results = read(ORIGINAL)
    assert results["plan"] == source["identity_sha256"] and results["measured_pairs"] == 80
    files = (Path(__file__), BASE / "GPU.sbatch", BASE / "CPU.sbatch", slots.PLAN,
             Path(slots.__file__), ORIGINAL, *map(Path, results["sources"]))
    assert all(sha(path) == checksum for path, checksum in results["sources"].items())
    record = dict(utc=now(), source=source["identity_sha256"], modes=MODES, measured_pairs=80,
                  source_sha256={str(path): sha(path) for path in files},
                  primary="Paired first-four-step translation error: mean-only versus spatial-only restoration",
                  secondary="External-versus-wrist mean-only restoration, exact current/full reference and norm partition",
                  new_training=0, new_rollouts=0, old_development_diagnosis_only=True)
    record["identity_sha256"] = digest(record)
    assert not PLAN.exists()
    write(PLAN, record)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert all(sha(path) == checksum for path, checksum in p["source_sha256"].items())
    source = slots.checked()
    assert p["source"] == source["identity_sha256"]
    return p, source


def split(clean, perturbed):
    delta = clean.float() - perturbed.float()
    mean = delta.mean(dim=1, keepdim=True)
    return mean, delta - mean


def prepared(clean, perturbed):
    import torch

    indices = {name: torch.as_tensor(slots.INDICES[name].copy(), device=perturbed[0].device)
               for name in VIEWS}
    norms = {name: [] for name in VIEWS}
    modes = {mode: [] for mode in MODES}
    for ref, current in zip(clean, perturbed, strict=True):
        layer = {mode: current.clone() for mode in MODES}
        for name, idx in indices.items():
            received = current.index_select(1, idx)
            mean, spatial = split(ref.index_select(1, idx), received)
            norm = [float(x.square().mean()) for x in (mean, spatial, mean + spatial)]
            assert abs(norm[0] + norm[1] - norm[2]) <= 1e-4 * max(norm[2], 1.)
            norms[name].append(norm)
            mean_value = (received.float() + mean).to(received.dtype)
            spatial_value = (received.float() + spatial).to(received.dtype)
            layer["mean_both"].index_copy_(1, idx, mean_value)
            layer["spatial_both"].index_copy_(1, idx, spatial_value)
            arm = "mean_external" if name == "current_external" else "mean_wrist"
            layer[arm].index_copy_(1, idx, mean_value)
        for mode in MODES:
            assert torch.equal(layer[mode][:, 392:], current[:, 392:])
            modes[mode].append(layer[mode])
    return modes, norms


def render(part, suite, tmp):
    _, source = checked()
    with patch.multiple(slots, BASE=BASE, checked=lambda: source):
        slots.render(part, suite, tmp)


def freeze_checkpoint(model, expected, count):
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    fingerprint = FrozenCheckpointFingerprint()
    assert fingerprint(model) == expected
    assert len(fingerprint.parameters) == count
    model.requires_grad_(False)
    assert fingerprint(model) == expected
    return fingerprint


def run(part):
    import torch
    from v259_gallery_attention import probe
    from wrappers.models import CurrentObservation

    allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p, source = checked()
    baseline = read(slots.parent.OLD_ACTIONS)["rows"]
    previous = {}
    for prev in read(ORIGINAL)["sources"]:
        previous.update(read(prev)["rows"])
    _, _, starts, archive = slots.replay.inputs(source["snapshot"])
    spec = probe.checked()
    point = spec["source_checkpoint"]
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rows = {}
    with TemporaryDirectory(dir="/tmp", prefix="current_background_components_") as tmp:
        for suite in ("clean", "plus"):
            subprocess.run([sys.executable, "-B", "-u", "-m", __spec__.name, "render", part, suite, tmp],
                           check=True)
        receipts = {str(f): sha(f) for suite in ("clean", "plus") for f in (out / suite).glob("*.json")
                    if f.stem in source["archive_render"]}
        assert len(receipts) == 30
        assert all(source["sources"][source["archive_render"][Path(f).stem]] == h for f, h in receipts.items())
        rt = slots.regional.restored(out, source, point, spec)
        fingerprint = freeze_checkpoint(rt.model, point["fingerprint"], 336)
        clean_memory = {}
        with torch.no_grad():
            for case in source["parts"][part]:
                anchor = source["pairs"][case]
                instruction = starts["cases"][case]["actual"]["instruction"]
                assert instruction == starts["cases"][anchor]["actual"]["instruction"]
                with (np.load(Path(tmp) / f"{anchor}.npz", allow_pickle=False) as a,
                      np.load(Path(tmp) / f"{case}.npz", allow_pickle=False) as b):
                    for lead in source["leads"]:
                        key = f"{case}:{lead}"
                        rec = baseline[key]
                        slots.regional.check_pair((a, b), out, anchor, case, lead, rec, source, archive)
                        clean, plus = (CurrentObservation(*(z[f"{lead}_{k}"] for k in ("image", "wrist", "pose")),
                                                          instruction) for z in (a, b))
                        seed = rec["seed"]
                        if (anchor, lead) not in clean_memory:
                            clean_memory[anchor, lead] = slots.regional.memory(rt, clean, seed)
                        cm, pm = clean_memory[anchor, lead], slots.regional.memory(rt, plus, seed)
                        action = slots.regional.action
                        old = previous[key]["actions"]
                        refs = dict(ood=action(rt, plus, seed, pm), all=action(rt, plus, seed, cm),
                                    current_both=action(rt, plus, seed, slots.regional.swap(
                                        cm, pm, slots.INDICES["current_both"])))
                        for mode, result in refs.items():
                            np.testing.assert_array_equal(result, old[mode])
                        interventions, norms = prepared(cm, pm)
                        actions = {name: result.tolist() for name, result in refs.items()}
                        actions.update({name: action(rt, plus, seed, memory).tolist()
                                        for name, memory in interventions.items()})
                        rows[key] = dict(case=case, lead=lead, task=rec["task"], actions=actions, norms=norms,
                                         seed=seed, physics=rec["exact_physics"])
                if len(rows) % 10 == 0:
                    print("CURRENT_COMPONENT_ACTION_PAIRS", part, len(rows), flush=True)
        assert len(rows) == 40 and fingerprint(rt.model) == point["fingerprint"]
    write(out / "completed.json", dict(plan=p["identity_sha256"], part=part, rows=rows, render_receipts=receipts,
                                       new_rollouts=0, training_updates=0, temporary_images_deleted=not Path(tmp).exists()))


def audit(*jobs):
    p, source = checked()
    old = {}
    for prev in read(ORIGINAL)["sources"]:
        old.update(read(prev)["rows"])
    parts, results, evidence = set(), {}, {}
    for job in jobs:
        slurm_done(job)
        path = BASE / f"GPU_{job}" / "completed.json"
        raw = read(path)
        assert raw["plan"] == p["identity_sha256"] and raw["temporary_images_deleted"]
        assert raw["new_rollouts"] == raw["training_updates"] == 0
        part = raw["part"]
        assert part not in parts
        parts.add(part)
        assert set(raw["rows"]) == {f"{c}:{t}" for c in source["parts"][part] for t in source["leads"]}
        assert len(raw["render_receipts"]) == 30 and all(sha(f) == h for f, h in raw["render_receipts"].items())
        for key, r in raw["rows"].items():
            assert r["seed"] == old[key]["seed"] and r["physics"] == old[key]["physics"]
            assert set(r["actions"]) == {"ood", "current_both", "all", *MODES}
            for mode in ("ood", "current_both", "all"):
                assert r["actions"][mode] == old[key]["actions"][mode]
            target = slots.xyz(r["actions"]["all"])
            errors = {name: float(np.sqrt(np.mean((slots.xyz(a) - target) ** 2)))
                      for name, a in r["actions"].items()}
            energy = {view: np.asarray(r["norms"][view], dtype=float) for view in VIEWS}
            assert all(v.shape == (8, 3) and np.isfinite(v).all() for v in energy.values())
            results[key] = dict(case=r["case"], task=r["task"], lead=r["lead"], errors=errors,
                                mean_energy_fraction={view: float(v[:, 0].sum() / v[:, 2].sum())
                                                      for view, v in energy.items()})
        evidence[str(path)] = sha(path)
    assert set(results) == set(old) and len(results) == 80
    table = {}
    for lead in source["leads"]:
        cohort = [r for r in results.values() if r["lead"] == lead]
        assert len(cohort) == 40
        table[str(lead)] = dict(
            rms_to_clean={name: slots.regional.paired(cohort, name, "ood")
                          for name in ("ood", "current_both", *MODES)},
            mean_minus_spatial=slots.regional.paired(cohort, "mean_both", "spatial_both"),
            mean_energy_fraction={view: float(np.median([r["mean_energy_fraction"][view] for r in cohort]))
                                  for view in VIEWS})
    dst = BASE / "verified.json"
    assert not dst.exists()
    write(dst, dict(utc=now(), plan=p["identity_sha256"], sources=evidence, measured_pairs=80,
                    training_updates=0, new_rollouts=0, summary=table, rows=results))
    print(table, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "render", "run", "audit"))
    cli.add_argument("args", nargs="*")
    args = cli.parse_args()
    {"freeze": freeze, "render": render, "run": run, "audit": audit}[args.stage](*args.args)
