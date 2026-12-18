"""Retrieve wrist object templates from different original clean episodes."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v182_joint_object_localization.probe import GRID
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import recover_and_compare as source
from v248_wrist_target_residual.qualify import AUDIT_JOB, TEACHER_JOB
from v252_clean_teacher_confidence.probe import errors, fit_maps, load


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
ARCHIVE = source.BASE / f"comparison_GPU_{TEACHER_JOB}"
FEATURES = {split: ARCHIVE / f"{split}.npz" for split in ("train", "validation")}
ARMS = ("prior", "ridge_dino", "gallery_only", "prior_gallery", "prior_shifted_gallery")
K = 5
SHIFT = (5, 7)
FUSION = .25


def unit(array):
    return array / np.maximum(np.linalg.norm(array, axis=-1, keepdims=True), 1e-8)


def retrieve(state, tokens, train_states, templates, episodes):
    """Use only task, current proprio, elapsed time and current wrist tokens at query time."""
    same_task = np.flatnonzero(np.argmax(train_states[:, :10], axis=1) == state[:10].argmax())
    assert same_task.size
    values = train_states[same_task, 10:]
    scale = np.maximum(values.std(axis=0), 1e-4)
    distance = np.square((values - state[10:]) / scale).mean(axis=1)
    neighbors = []
    seen = set()
    for i in same_task[np.argsort(distance, kind="stable")]:
        ep = int(episodes[i])
        if ep in seen:
            continue
        seen.add(ep)
        neighbors.append(i)
        if len(neighbors) == K:
            break
    return (unit(tokens) @ templates[neighbors].T).mean(axis=1), neighbors


def fuse(prior, scores):
    rank = (rankdata(scores, axis=1, method="average") - 1) / 195
    return prior + FUSION * prior.max(axis=1, keepdims=True) * (2 * rank - 1)


def fixture():
    states = np.zeros((3, 19))
    states[:, 0] = 1
    states[2, :2] = 0, 1
    tokens = np.repeat([[0., 1.]], 196, axis=0)
    tokens[22] = 1, 0
    scores, neighbors = retrieve(states[0], tokens, states, np.array([[1., 0.], [-1., 0.], [-1., 0.]]), [7, 7, 9])
    assert neighbors == [0] and scores.argmax() == 22
    flat = np.ones((1, 196))
    assert np.array_equal(fuse(flat, flat), flat)
    assert fuse(flat, scores[None]).argmax() == 22


def freeze():
    fixture()
    assert not PLAN.exists()
    original, extraction = source.checked()
    receipt = read(ARCHIVE / "completed.json")
    assert receipt["plan"] == extraction["identity_sha256"] and receipt["frozen_dino_verified"]
    assert all(sha(f) == receipt["sources"][str(f)] for f in FEATURES.values())
    files = (Path(__file__), BASE / "SCREEN_CPU.sbatch", source.measure.PLAN, source.PLAN,
             ARCHIVE / "completed.json", *FEATURES.values())
    plan = dict(utc=now(), original=original["identity_sha256"], original_clean_only=True,
                query="current wrist tokens, task, current proprio, elapsed frame",
                gallery="L2 mean clean training object patch descriptor, one nearest window per distinct episode",
                k=K, fusion_weight=FUSION, optical_shift=SHIFT, arms=ARMS,
                metric="episode-weighted localization error, paired 95% resampling, one-grid-cell hit",
                success_gate="paired upper bounds below zero vs ridge_dino and prior_shifted_gallery on all 47 fixed clean windows",
                files={str(f): sha(f) for f in files})
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)
    print(plan["identity_sha256"], flush=True)


def measure(values, episodes, selected):
    group = np.unique(episodes[selected])
    samples = [values[selected & (episodes == ep)] for ep in group]
    mean = np.array([a.mean(0) for a in samples])
    hit = np.array([(a <= 256 / 14).mean(0) for a in samples])
    draws = np.random.default_rng(257).integers(0, len(group), (10000, len(group)))
    differences = mean[:, [ARMS.index("prior_gallery")]] - mean
    interval = np.quantile(differences[draws].mean(axis=1), [.025, .975], axis=0).T
    return dict(windows=int(selected.sum()), episodes=len(group),
                px=dict(zip(ARMS, mean.mean(0).tolist(), strict=True)),
                hit=dict(zip(ARMS, hit.mean(0).tolist(), strict=True)),
                gallery_minus95=dict(zip(ARMS, interval.tolist(), strict=True)))


def run():
    fixture()
    slurm_done(TEACHER_JOB)
    slurm_done(AUDIT_JOB)
    plan = read(PLAN)
    assert plan["identity_sha256"] == digest({k: v for k, v in plan.items() if k != "identity_sha256"})
    assert plan["original_clean_only"] and all(sha(f) == h for f, h in plan["files"].items())
    original, _ = source.checked()
    assert original["identity_sha256"] == plan["original"]
    train, held = (load(original, split, path) for split, path in FEATURES.items())
    assert len(set(train["episode"])) == 148 and len(set(held["episode"])) == 24
    assert not (set(train["episode"]) & set(held["episode"])) and len(held["rows"]) == 47
    assert all(r["window"]["split"] == "train" for r in train["rows"])
    assert all(r["window"]["split"] == "validation" for r in held["rows"])
    train_features = unit(train["visual"])
    supports = [r["views"]["wrist_image"]["target"]["support"] for r in train["rows"]]
    assert all(s and 0 <= min(s) <= max(s) < 196 for s in supports)
    templates = unit(np.array([row[s].mean(0) for row, s in zip(train_features, supports, strict=True)]))
    score, matches = zip(*(retrieve(state, tokens, train["states"], templates, train["episode"])
                         for state, tokens in zip(held["states"], held["visual"], strict=True)), strict=True)
    score = np.array(score)
    shifted = np.roll(score.reshape(-1, 14, 14), SHIFT, axis=(1, 2)).reshape(-1, 196)
    prior, correction = fit_maps(train, np.ones(len(templates), dtype=bool), held["states"], held["visual"])
    locations = np.stack([z.argmax(1) for z in (prior, prior + correction, score, fuse(prior, score), fuse(prior, shifted))], axis=1)
    values = 256 * np.linalg.norm(GRID[locations] - held["coords"][:, None], axis=-1)
    assert np.array_equal(values[:, :2], np.array(errors(prior, correction, held["coords"])).T)
    scope = {"all": np.ones(len(values), dtype=bool)}
    for lo, hi in source.measure.BANDS:
        scope[f"{lo}_{hi}"] = np.array([r["lead_band"] == [lo, hi] for r in held["rows"]])
    results = {name: measure(values, held["episode"], mask) for name, mask in scope.items()}
    upper = results["all"]["gallery_minus95"]
    passed = all(upper[k][1] < 0 for k in ("ridge_dino", "prior_shifted_gallery"))
    rows = [dict(window=r["window"], lead_band=r["lead_band"], gallery=[train["rows"][j]["window"] for j in idx],
                 location=dict(zip(ARMS, locations[i].tolist(), strict=True)),
                 px=dict(zip(ARMS, values[i].tolist(), strict=True)))
            for i, (r, idx) in enumerate(zip(held["rows"], matches, strict=True))]
    result = BASE / "verified.json"
    assert not result.exists()
    write(result, dict(utc=now(), status="completed", plan=plan["identity_sha256"],
                       policy_updates=0, new_rollouts=0, train_windows=len(templates), train_episodes=148,
                       next_stage_gate_passed=passed, results=results, rows=rows))
    print(results, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    freeze() if parser.parse_args().stage == "freeze" else run()
