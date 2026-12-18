"""Probe equal-size current-memory interventions before two distinct grasps."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
from statistics import mean, median

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v227_clean_metric_geometry.depth import read


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
SUPPORT = BASE.parent / "v372_background_regression_replay/clean_second_object_support_20261122.json"
REGISTRATION = BASE.parent / "v318_original_grasp_events/plan.json"
PROJECTION = BASE.parent / "v319_grasp_projection_coverage/verified.json"
NATIVE = BASE.parent / "v365_camera_isolation/plan.json"
GALLERY = BASE.parent / "v259_gallery_attention/plan.json"
PHASES = ("first", "second")
VIEWS = ("agentview", "robot0_eye_in_hand")
COLUMNS = np.arange(784).reshape(2, 14, 2, 14)
STRENGTH = .25
PROJECTION_SIDE = 128
OBSERVATION_SIDE = 256


def regions(xy, view):
    x, y = np.asarray(xy, dtype=float)
    assert -0.5 <= x < PROJECTION_SIDE - .5 and -0.5 <= y < PROJECTION_SIDE - .5
    col, row = np.clip(np.floor((np.array([x, y]) + .5) * 14 / PROJECTION_SIDE - .5).astype(int), 0, 12)
    a = COLUMNS[0, row:row+2, view, col:col+2].ravel()
    # The closest non-overlapping 2 by 2 square controls for camera, count and locality.
    controls = [(r, c) for r in range(13) for c in range(13)
                if abs(r-row) >= 2 or abs(c-col) >= 2]
    nr, nc = min(controls, key=lambda rc: ((rc[0]-row)**2 + (rc[1]-col)**2, rc))
    b = COLUMNS[0, nr:nr+2, view, nc:nc+2].ravel()
    assert len(a) == len(b) == 4 and not set(a) & set(b)
    return a, b


def freeze():
    assert not PLAN.exists()
    support, reg, proj, native, gallery = map(read, (SUPPORT, REGISTRATION, PROJECTION, NATIVE, GALLERY))
    assert support["original_clean_only"] and reg["original_clean_only"] and proj["only_original_clean"]
    assert gallery["source_checkpoint"]["receipt"]["sha256"] == native["checkpoint"]
    assert all(sha(p) == h for p, h in support["sources"].items())
    split_path = ROOT / "dataset_split_v3.json"
    split = {r["episode_index"]: r for r in read(split_path)["episodes"]}
    demos = {r["episode"]: r for task in reg["tasks"].values() for r in task["records"]}
    pixels = {(r["episode"], r["frame"], r["target"]): r["views"] for r in proj["rows"] if r["lead"] == 16}
    sources = [SUPPORT, REGISTRATION, PROJECTION, NATIVE, GALLERY, split_path, Path(__file__),
               BASE / "GPU.sbatch", BASE / "AUDIT.sbatch",
               BASE.parent / "v273_wrist_region_action_causality/diagnose.py"]
    rows = []
    for r in support["rows"]:
        if r["split"] != "validation":
            continue
        ep = r["episode"]
        d = demos[ep]
        assert split[ep]["split"] == d["split"] == "validation" and split[ep]["task_index"] == r["original_task"]
        p = ROOT / d["source_input"]
        assert sha(p) == d["source_input_sha256"]
        sources.append(p)
        for path, expected in [(d["original_parquet"], d["parquet_sha256"]),
                               *((v["path"], v["sha256"]) for v in d["existing_videos"].values())]:
            file = ROOT / path
            assert sha(file) == expected
            sources.append(file)
        with np.load(p, allow_pickle=False) as arrays:
            mapping = arrays["raw_frames"]
            windows = {}
            for phase in PHASES:
                q = r[phase]
                (local,) = np.flatnonzero(mapping == q["frame"])
                assert local + 8 <= len(mapping)
                cams = pixels[ep, q["frame"], q["target"]]
                assert tuple(c["name"] for c in cams) == VIEWS
                windows[phase] = dict(local=int(local), raw=q["frame"], target=q["target"],
                                      pixels={c["name"]: c["pixel_128"] for c in cams})
        assert windows["first"]["local"] < windows["second"]["local"]
        assert windows["first"]["target"] != windows["second"]["target"]
        rows.append(dict(episode=ep, task=r["original_task"], task_name=r["task_name"],
                         registration=str(p), seed=373000 + ep, windows=windows))
    rows.sort(key=lambda r: (r["task"], r["episode"]))
    assert len(rows) == len({r["episode"] for r in rows}) == 42
    proof = dict(utc=now(), checkpoint=native["checkpoint"], clean_fixture=native["fixture"],
                 input_hashes=native["input_hashes"], rows=rows, fraction=STRENGTH,
                 projection_side=PROJECTION_SIDE, observation_side=OBSERVATION_SIDE,
                 action_contract="original raw first six values and binary action gripper = raw gripper < 0",
                 only_validation_inputs=True, optimizer_updates=0, new_rollouts=0,
                 sources={str(p): sha(p) for p in sorted(set(sources))})
    proof["identity_sha256"] = digest(proof)
    assert not PLAN.exists()
    write(PLAN, proof)
    print("LOCKED_CLEAN_EPISODE_PAIRS", len(rows), flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert p["only_validation_inputs"] and p["optimizer_updates"] == p["new_rollouts"] == 0
    assert all(sha(f) == h for f, h in p["sources"].items())
    return p


def perturb(memory, xy, view):
    import torch

    a, b = regions(xy, view)
    device = memory[0].device
    idx = [torch.as_tensor(q.copy(), device=device) for q in (a, b)]
    reference = np.setdiff1d(COLUMNS[0, :, view, :].ravel(), np.r_[a, b])
    background = torch.as_tensor(reference.copy(), device=device)
    altered = [[], []]
    rms = [[], []]
    for layer in memory:
        assert layer.shape == (1, 784, 2048)
        centre = layer.index_select(1, background).float().mean(1, keepdim=True)
        old = [layer.index_select(1, q).float() for q in idx]
        difference = [centre - x for x in old]
        lengths = [float(x.square().mean().sqrt()) for x in difference]
        budget = STRENGTH * min(lengths)
        assert budget > 0 and np.isfinite(lengths).all()
        for arm, (q, source, direction, length) in enumerate(zip(idx, old, difference, lengths, strict=True)):
            values = (source + direction * (budget / length)).to(layer.dtype)
            realized = float((values.float() - source).square().mean().sqrt())
            altered[arm].append(layer.clone().index_copy_(1, q, values))
            rms[arm].append(realized)
    return altered, rms


def verified_actions(table, registration, start):
    actions = np.stack(table.iloc[start:start+8]["action"]).astype(np.float32)
    expert = registration[start:start+8].astype(np.float32)
    assert actions.shape == expert.shape == (8, 7)
    assert np.isin(expert[:, 6], (-1., 1.)).all()
    expert[:, 6] = expert[:, 6] < 0
    assert np.array_equal(actions, expert)


def run():
    import torch
    from v6.data import Windows
    from v251_pregrasp_action_causality.diagnose import actions
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint
    from v363_shared_noise_flow.sensor_input_audit import observation
    from v218_proprio_memory_projection.screen import losses
    from wrappers.models import CurrentObservation

    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p, spec = checked(), gallery.checked()
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rt = native.restored(out, p, spec["source_checkpoint"], spec)
    fingerprint = FrozenCheckpointFingerprint()
    initial = fingerprint(rt.model)
    assert initial == spec["source_checkpoint"]["fingerprint"]
    rt.model.eval().requires_grad_(False)
    old = p["clean_fixture"]
    archive = observation(old)
    assert archive["hashes"] == p["input_hashes"]
    obs = CurrentObservation(*(archive[k] for k in ("external", "wrist", "proprio", "instruction")))
    f = Path(old["metadata"]).with_name("actions.npy")
    assert sha(f) == old["executed_action_array_sha256"]
    expected = np.load(f, allow_pickle=False)[:8].copy()
    expected[:, 6] = expected[:, 6] < 0
    scores = []
    data = Windows("validation")
    with torch.no_grad():
        np.testing.assert_array_equal(actions(rt, obs, old["policy_seed"]), expected)
        for row in p["rows"]:
            measurements = {}
            for phase in PHASES:
                window = row["windows"][phase]
                t, ep, seed = window["local"], row["episode"], row["seed"]
                table, _ = data.episode(ep)
                with np.load(row["registration"], allow_pickle=False) as registration:
                    verified_actions(table, registration["expert_actions"], t)
                item = data.at(dict(episode_index=ep, frame=t, split="validation", task_index=row["task"]))
                current = item["current"]
                assert current.image.shape == current.wrist_image.shape == (OBSERVATION_SIDE, OBSERVATION_SIDE, 3)
                memory = native.memory(rt, current, seed)
                base = native.action(rt, current, seed, memory)
                if not scores:
                    np.testing.assert_array_equal(actions(rt, current, seed), base)
                view_results = {}
                for v, view in enumerate(VIEWS):
                    xy = window["pixels"][view]
                    if any(row["windows"][p]["pixels"][view] is None for p in PHASES):
                        continue
                    variants, rms = perturb(memory, xy, v)
                    actual = [native.action(rt, current, seed, x) for x in variants]
                    view_results[view] = dict(zip(("target", "nearby"), (
                        dict(xyz_rms=float(np.mean((a[:4,:3] - base[:4,:3])**2)**.5),
                             xyz_rotation_mae=losses(rt, a, item), layer_edit_rms=values)
                        for a, values in zip(actual, rms, strict=True)), strict=True))
                measurements[phase] = dict(base_mae=losses(rt, base, item), views=view_results)
            scores.append(dict(episode=row["episode"], task=row["task"], results=measurements))
            if len(scores) % 6 == 0:
                print("SECOND_OBJECT_READER", len(scores), flush=True)
    assert len(scores) == 42 and fingerprint(rt.model) == initial
    write(out / "completed.json", dict(utc=now(), plan=p["identity_sha256"], rows=scores, fingerprint=True,
                                      archived_native_action_exact=True, optimizer_updates=0, new_rollouts=0))


def audit(job):
    from v166_clean_object_motion_readout.probe import slurm_done

    slurm_done(job)
    p = checked()
    source = BASE / f"GPU_{job}/completed.json"
    d = read(source)
    assert d["plan"] == p["identity_sha256"] and d["fingerprint"] and d["archived_native_action_exact"]
    assert d["optimizer_updates"] == d["new_rollouts"] == 0
    assert [r["episode"] for r in d["rows"]] == [r["episode"] for r in p["rows"]]
    stats = {}
    for v in VIEWS:
        paired, by_task, norm_ratios = [], defaultdict(list), []
        for r, planned in zip(d["rows"], p["rows"], strict=True):
            assert r["task"] == planned["task"]
            expected = all(planned["windows"][phase]["pixels"][v] is not None for phase in PHASES)
            assert all((v in r["results"][phase]["views"]) == expected for phase in PHASES)
            if not expected:
                continue
            contrasts = []
            for phase in PHASES:
                a = r["results"][phase]["views"][v]
                contrasts.append(a["target"]["xyz_rms"] - a["nearby"]["xyz_rms"])
                t, c = (np.array(a[x]["layer_edit_rms"]) for x in ("target", "nearby"))
                assert t.shape == c.shape == (8,) and (t > 0).all() and (c > 0).all()
                norm_ratios.extend((t / c).tolist())
            by_task[r["task"]].append(contrasts[1] - contrasts[0])
            paired.append(contrasts)
        assert paired and all(np.isfinite(x).all() for x in paired)
        tasks = np.array([mean(rows) for rows in by_task.values()])
        rng = np.random.default_rng(373)
        bootstrap = tasks[rng.integers(0, len(tasks), size=(10000, len(tasks)))].mean(1)
        stats[v] = dict(episodes=len(paired), tasks=len(tasks), median_target_minus_nearby={
            q: median(value[i] for value in paired) for i, q in enumerate(PHASES)},
            task_mean_second_minus_first=float(tasks.mean()), task_descriptive95=np.quantile(bootstrap,[.025,.975]).tolist(),
            realized_target_over_control_rms=np.quantile(norm_ratios,[.05,.5,.95]).tolist())
    write(BASE / "verified.json", dict(utc=now(), job=job, source_sha256=sha(source), plan=p["identity_sha256"],
         stats=stats, paired_validation_only=True, optimizer_updates=0, new_rollouts=0))
    print(stats, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "audit"))
    cli.add_argument("job", nargs="?")
    a = cli.parse_args()
    if a.stage == "audit":
        audit(a.job)
    else:
        {"freeze": freeze, "run": run}[a.stage]()
