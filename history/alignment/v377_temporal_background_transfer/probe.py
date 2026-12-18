"""Measure whether a matched background correction transfers across grasp stages."""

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

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v374_second_object_background import replay as prior
from v375_current_spatial_envelope import fit_and_screen as starts, spatial
from v376_spatial_band_causality.probe import packed, rms, with_current


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
ARCHIVE = prior.BASE / "GPU_7239271/completed.json"
SNAPSHOTS = prior.BASE / "CPU_7239270/completed.json"
OLD_AUDIT = prior.BASE / "verified.json"
CONDITIONS = ("background", "same_state", "reset", "reset_external",
              "reset_matched", "other_background_matched")
SECOND = ("first_grasp", "reset_vs_first_matched", "first_vs_reset_matched")


def matched(a, b):
    first, second = rms(a), rms(b)
    common = torch.minimum(first, second)
    return a * (common / first.clamp_min(1e-8)), b * (common / second.clamp_min(1e-8))


def first_four_error(actions, reference):
    difference = np.asarray(actions, dtype=np.float64)[:4, :3] - np.asarray(reference)[:4, :3]
    return float(np.sqrt(np.mean(difference**2)))


def fixture():
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(377)
    current = torch.randn(8, 2, 196, 2048, generator=rng).to(torch.bfloat16).float()
    a, b = (torch.randn(current.shape, generator=rng) * scale for scale in (.7, .2))
    x, y = matched(a, b)
    torch.testing.assert_close(rms(x), rms(y), rtol=1e-6, atol=0)
    indices = spatial.POSITIONS.reshape(-1)
    original = [torch.full((1, 784, 2048), 8., dtype=torch.bfloat16) for _ in range(8)]
    modified = with_current(original, current + x, indices)
    assert torch.equal(packed(modified, indices), (current + x).to(torch.bfloat16).float())
    assert all(torch.equal(a[:, 392:], b[:, 392:]) for a, b in zip(original, modified, strict=True))
    z = torch.zeros_like(x)
    assert all(torch.count_nonzero(i) == 0 for i in matched(x, z))


def freeze():
    assert not PLAN.exists()
    fixture()
    stages, initial = prior.checked(), starts.checked()
    old, receipt, proof = map(read, (ARCHIVE, OLD_AUDIT, SNAPSHOTS))
    assert sha(ARCHIVE) == receipt["source_sha256"]
    assert old["plan"] == proof["plan"] == receipt["plan"] == stages["identity_sha256"]
    assert old["models_frozen"] and old["optimizer_updates"] == old["scored_rollouts"] == 0
    assert initial["checkpoint"] == stages["checkpoint"]
    grouping = {parent: [] for parent in stages["episodes"]}
    observed = {row["case_id"]: row for row in initial["clean"] + initial["background"]}
    assert len(grouping) == 12 and len(stages["matched_pairs"]) == 24
    assert set(grouping) | set(stages["matched_pairs"]) <= observed.keys()
    for case, parent in stages["matched_pairs"].items():
        a, b = (observed[k] for k in (parent, case))
        assert (a["task_index"], a["init_state_id"], a["policy_seed"]) == (
            b["task_index"], b["init_state_id"], b["policy_seed"])
        grouping[parent].append(case)
    assert all(len(children) == 2 for children in grouping.values())
    files = (Path(__file__), BASE / "GPU.sbatch", BASE / "CPU.sbatch",
             prior.PLAN, starts.PLAN, Path(prior.__file__), Path(spatial.__file__),
             ARCHIVE, SNAPSHOTS, OLD_AUDIT, *map(Path, old["sources"]))
    plan = dict(utc=now(), checkpoint=stages["checkpoint"], groups=grouping,
                conditions=dict(first=CONDITIONS, second=CONDITIONS + SECOND),
                primary="first four translation actions, absolute RMS to matched clean at each stage",
                primary_contrasts=("reset-background", "reset_matched-other_background_matched"),
                scope="archived exposed-development matched states, privileged references only",
                noise_rule="original stage score_seed at reset and both grasp phases, paired within trajectory",
                sources={str(f): sha(f) for f in files})
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)
    print("LOCKED_TEMPORAL_TRANSFER", len(grouping), len(stages["matched_pairs"]), plan["identity_sha256"], flush=True)


def checked():
    plan = read(PLAN)
    assert plan["identity_sha256"] == digest({k: v for k, v in plan.items() if k != "identity_sha256"})
    assert all(sha(f) == h for f, h in plan["sources"].items())
    return plan


def render(suite, scratch):
    checked()
    p, snapshots = prior.checked(), read(SNAPSHOTS)
    slurm_done(snapshots["job"])
    assert snapshots["plan"] == p["identity_sha256"]
    assert sha(snapshots["snapshot_file"]) == snapshots["snapshot_sha256"]
    refs = prior.old.starts.checked()
    with (patch.multiple(prior.old, BASE=BASE, inputs=lambda _: (p, p, refs, snapshots)),
          patch.object(prior.snapshots, "LEADS", prior.PHASES)):
        prior.old.render(snapshots["job"], suite, scratch)


def reset_memory(rt, row, seed, indices):
    from v273_wrist_region_action_causality import diagnose as native
    from v369_local_background_memory.probe import archived

    obs, expected, state = archived(row)
    baseline_seed = row["policy_seed"]
    original = native.memory(rt, obs, baseline_seed)
    np.testing.assert_array_equal(native.action(rt, obs, baseline_seed, original), expected)
    memory = original if seed == baseline_seed else native.memory(rt, obs, seed)
    return packed(memory, indices), state


def score(rt, out, scratch, plan):
    from v273_wrist_region_action_causality import diagnose as native
    from wrappers.models import CurrentObservation

    stage, initial = prior.checked(), starts.checked()
    archived = read(ARCHIVE)
    previous = {r["case"]: r for r in archived["rows"]}
    for path, expected in archived["sources"].items():
        src = Path(path)
        assert sha(out / src.parent.name / src.name) == expected
    rows_by_case = {row["case_id"]: row for row in initial["clean"] + initial["background"]}
    probes = prior.old.starts.checked()["cases"]
    indices = spatial.POSITIONS.to("cuda").reshape(-1)
    results = []
    for parent, cases in plan["groups"].items():
        episode = stage["episodes"][parent]
        seed = episode["score_seed"]
        a, state = reset_memory(rt, rows_by_case[parent], seed, indices)
        reset = {}
        for case in cases:
            other, other_state = reset_memory(rt, rows_by_case[case], seed, indices)
            np.testing.assert_array_equal(state, other_state)
            reset[case] = a - other
        del a, other
        cache = {}
        for case, other in (cases, cases[::-1]):
            instruction = probes[parent]["actual"]["instruction"]
            assert instruction == probes[case]["actual"]["instruction"]
            first_delta = None
            with (np.load(Path(scratch) / f"{parent}.npz", allow_pickle=False) as clean,
                  np.load(Path(scratch) / f"{case}.npz", allow_pickle=False) as shift):
                for phase in prior.PHASES:
                    old = previous[case]["phases"][phase]
                    assert old["seed"] == seed
                    for suite, key, arrays in (("clean", parent, clean), ("plus", case, shift)):
                        receipt = read(out / suite / f"{key}.json")["frames"][phase]
                        prior.geometry.check_arrays(arrays, phase, receipt)
                        assert receipt["exact_physics_hash"] == old["physics"]
                    left, right = (
                        CurrentObservation(*(x[f"{phase}_{key}"] for key in ("image", "wrist", "pose")), instruction)
                        for x in (clean, shift)
                    )
                    if phase not in cache:
                        m = native.memory(rt, left, seed)
                        cache[phase] = packed(m, indices), native.action(rt, left, seed, m)
                    clean_current, target = cache[phase]
                    shifted = native.memory(rt, right, seed)
                    raw = native.action(rt, right, seed, shifted)
                    original = packed(shifted, indices)
                    exact = native.action(rt, right, seed, with_current(shifted, clean_current, indices))
                    for key, value in (("clean", target), ("background", raw), ("current_both", exact)):
                        np.testing.assert_array_equal(value, old["plans"][key])
                    delta = clean_current - original
                    own, wrong = matched(reset[case], reset[other])
                    ext = reset[case].clone()
                    ext[:, 1].zero_()
                    proposed = dict(reset=reset[case], reset_external=ext,
                                    reset_matched=own, other_background_matched=wrong)
                    if first_delta is not None:
                        small_reset, small_first = matched(reset[case], first_delta)
                        proposed.update(first_grasp=first_delta, reset_vs_first_matched=small_reset,
                                        first_vs_reset_matched=small_first)
                    assert tuple(proposed) == tuple(plan["conditions"][phase][2:])
                    actions, strength, direction = dict(background=raw.tolist(), same_state=exact.tolist()), {}, {}
                    for method, correction in proposed.items():
                        variant = with_current(shifted, original + correction, indices)
                        realised = packed(variant, indices) - original
                        strength[method] = float(rms(realised))
                        denom = (rms(delta) * rms(realised)).clamp_min(1e-8)
                        direction[method] = float((realised * delta).mean() / denom)
                        actions[method] = native.action(rt, right, seed, variant).tolist()
                    results.append(dict(case=case, clean=parent, other_background=other,
                                        task=episode["task"], phase=phase, seed=seed, clean_actions=target.tolist(),
                                        actions=actions, realized_rms=strength, cosine_to_same_state=direction))
                    if phase == "first":
                        first_delta = delta
        print("TEMPORAL_TRANSFER_ROWS", len(results), flush=True)
    return results


@torch.no_grad()
def run():
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan = checked()
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    with TemporaryDirectory(prefix="researcher_temporal_transfer_", dir="/tmp") as scratch:
        for suite in ("clean", "plus"):
            subprocess.run([sys.executable, "-B", "-u", "-m", "v377_temporal_background_transfer.probe",
                            "render", suite, scratch], check=True)
        spec = gallery.checked()
        rt = native.restored(out, plan, spec["source_checkpoint"], spec)
        fingerprint = FrozenCheckpointFingerprint()
        state = fingerprint(rt.model)
        assert state == spec["source_checkpoint"]["fingerprint"]
        rt.model.eval().requires_grad_(False)
        rows = score(rt, out, scratch, plan)
        assert fingerprint(rt.model) == state and len(rows) == 48
    write(out / "completed.json", dict(utc=now(), plan=plan["identity_sha256"], checkpoint=plan["checkpoint"],
                                      frozen=True, optimizer_updates=0, scored_rollouts=0, rows=rows))


def paired(errors, a, b):
    tasks = defaultdict(list)
    for row, values in errors:
        tasks[row["task"]].append(values[a] - values[b])
    task_means = np.array([np.mean(v) for v in tasks.values()])
    rng = np.random.default_rng(377)
    samples = task_means[rng.integers(0, len(tasks), (10000, len(tasks)))].mean(axis=1)
    counts = [values[a] - values[b] for _, values in errors]
    return dict(task_paired_mean=float(task_means.mean()), task_descriptive_95=np.quantile(samples, [.025, .975]).tolist(),
                lower=sum(x < 0 for x in counts), higher=sum(x > 0 for x in counts))


def audit(job):
    slurm_done(job)
    plan = checked()
    file = BASE / f"GPU_{job}/completed.json"
    raw, previous = read(file), read(ARCHIVE)
    assert raw["plan"] == plan["identity_sha256"] and raw["checkpoint"] == plan["checkpoint"]
    assert raw["frozen"] and raw["optimizer_updates"] == raw["scored_rollouts"] == 0
    old = {r["case"]: r for r in previous["rows"]}
    expected = {(k, c, phase) for k, variants in plan["groups"].items() for c in variants for phase in prior.PHASES}
    assert len(raw["rows"]) == len(expected) == 48
    assert {(r["clean"], r["case"], r["phase"]) for r in raw["rows"]} == expected
    results = {}
    for phase, keys in plan["conditions"].items():
        errors = []
        comparisons = [("reset", "background"), ("reset_matched", "other_background_matched"),
                       ("reset_external", "background")]
        match_names = [("reset_matched", "other_background_matched")]
        if phase == "second":
            comparisons += [("first_grasp", "background"), ("first_vs_reset_matched", "reset_vs_first_matched")]
            match_names += [("first_vs_reset_matched", "reset_vs_first_matched")]
        for r in (r for r in raw["rows"] if r["phase"] == phase):
            ref = old[r["case"]]["phases"][phase]
            assert r["other_background"] in plan["groups"][r["clean"]] and r["other_background"] != r["case"]
            assert r["seed"] == ref["seed"] and r["task"] == old[r["case"]]["task"]
            assert list(r["actions"]) == keys and r["clean_actions"] == ref["plans"]["clean"]
            assert r["actions"]["background"] == ref["plans"]["background"]
            assert r["actions"]["same_state"] == ref["plans"]["current_both"]
            assert all(np.asarray(a).shape == (8, 7) and np.isfinite(a).all() for a in r["actions"].values())
            assert all(np.isfinite(x) and abs(x) <= 1.00001 for x in r["cosine_to_same_state"].values())
            errors.append((r, {k: first_four_error(a, r["clean_actions"]) for k, a in r["actions"].items()}))
        ratios = {}
        for a, b in match_names:
            ratio = [r["realized_rms"][a] / r["realized_rms"][b] for r, _ in errors]
            assert all(.98 < v < 1.02 for v in ratio)
            ratios[f"{a}/{b}"] = [min(ratio), max(ratio)]
        results[phase] = dict(cases=len(errors), tasks=len({r["task"] for r, _ in errors}),
                              median_RMS={k: float(np.median([v[k] for _, v in errors])) for k in keys},
                              median_direction_cosine={k: float(np.median([r["cosine_to_same_state"][k]
                                                                          for r, _ in errors])) for k in keys[2:]},
                              contrasts={f"{a}-{b}": paired(errors, a, b) for a, b in comparisons}, realized_ratios=ratios)
    write(BASE / "verified.json", dict(utc=now(), job=job, source_sha256=sha(file), results=results,
                                     plan=plan["identity_sha256"], optimizer_updates=0, scored_rollouts=0))
    print(results, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "render", "run", "audit"))
    parser.add_argument("args", nargs="*")
    parsed = parser.parse_args()
    {"freeze": freeze, "render": render, "run": run, "audit": audit}[parsed.stage](*parsed.args)
