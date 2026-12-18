"""Compare wrist template descriptors that subtract nearby visual context."""

from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write
from v182_joint_object_localization.probe import GRID
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import recover_and_compare as original
from v252_clean_teacher_confidence.probe import load
from v257_clean_target_gallery import screen as gallery
from v268_clean_target_map_selection import screen as adaptive


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
RESULT = BASE / "verified.json"
ARMS = ("raw_gallery", "frame_centered", "local_contrast", "shifted_local_contrast")


def ring_weights():
    coords = np.stack(np.unravel_index(np.arange(196), (14, 14)), axis=-1)
    delta = coords[:, None] - coords[None]
    ring = np.max(np.abs(delta), axis=-1) == 2
    return ring / ring.sum(axis=-1, keepdims=True)


def descriptor(tokens, scheme, ring):
    tokens = np.asarray(tokens, dtype=np.float32)
    if scheme == "raw_gallery":
        return gallery.unit(tokens)
    if scheme == "frame_centered":
        return gallery.unit(tokens - tokens.mean(axis=-2, keepdims=True))
    assert scheme == "local_contrast"
    return gallery.unit(tokens - ring @ tokens)


def fixture():
    ring = ring_weights().astype(np.float32)
    np.testing.assert_allclose(ring.sum(axis=1), 1, atol=5e-7, rtol=0)
    assert ring[0].nonzero()[0].tolist() == [2, 16, 28, 29, 30]
    assert len(ring[7 * 14 + 7].nonzero()[0]) == 16
    sample = np.random.default_rng(272).normal(size=(196, 16)).astype(np.float32)
    d = descriptor(sample, "local_contrast", ring)
    shifted = descriptor(sample + np.linspace(-2, 2, 16), "local_contrast", ring)
    np.testing.assert_allclose(d, shifted, atol=1e-6, rtol=0)
    # A partial neighbor set at an image edge cannot pull from the opposite edge.
    isolated = np.zeros((196, 16), dtype=np.float32)
    isolated[-1, 0] = 1
    assert not descriptor(isolated, "local_contrast", ring)[0].any()
    return ring


def freeze():
    fixture()
    assert not PLAN.exists()
    cohort, _ = original.checked()
    old = read(gallery.PLAN)
    assert old["original_clean_only"] and old["original"] == cohort["identity_sha256"]
    assert all(sha(f) == h for f, h in old["files"].items())
    files = (Path(__file__), BASE / "SCREEN_CPU.sbatch", gallery.PLAN, gallery.BASE / "verified.json",
             Path(gallery.__file__), adaptive.BASE / "verified.json", *gallery.FEATURES.values())
    plan = dict(utc=now(), cohort=cohort["identity_sha256"], original_clean_only=True,
                sources={str(f): sha(f) for f in files}, arms=ARMS,
                descriptor="projected current DINOv2 patch minus mean of distance-two Chebyshev neighbors; unit norm",
                control="image-wide mean subtraction; raw descriptor; fixed within-frame displaced candidate scores",
                templates="original target support averaged, one nearest match per distinct clean training episode",
                gate="episode paired upper 95% difference below zero versus both raw and shifted, and mean improves on frame centering",
                splits="same frozen 148 train and 24 held-out demonstration groups as v257",
                inputs_changed=False, optimizer_updates=0, added_rollouts=0)
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)
    print(plan["identity_sha256"], flush=True)


def score(train, held, supports, scheme, ring):
    tf = descriptor(train["visual"], scheme, ring)
    hf = held["visual"] if scheme == "raw_gallery" else descriptor(held["visual"], scheme, ring)
    templates = gallery.unit(np.array([row[s].mean(0) for row, s in zip(tf, supports, strict=True)]))
    scores = []
    neighbors = []
    for pose, features in zip(held["states"], hf, strict=True):
        values, selected = gallery.retrieve(pose, features, train["states"], templates, train["episode"])
        scores.append(values)
        neighbors.append(selected)
    return np.stack(scores), neighbors


def summarize(errors, held, mask):
    ids = held["episode"]
    episodes = np.unique(ids[mask])
    per_episode = np.stack([errors[mask & (ids == e)].mean(0) for e in episodes])
    draws = np.random.default_rng(272).integers(0, len(episodes), (10_000, len(episodes)))
    diffs = per_episode[:, [2]] - per_episode
    ci = np.quantile(diffs[draws].mean(1), [.025, .975], axis=0).T
    return dict(windows=int(mask.sum()), episodes=len(episodes),
                mean_px=dict(zip(ARMS, per_episode.mean(0).tolist(), strict=True)),
                local_minus_ci95=dict(zip(ARMS, ci.tolist(), strict=True)))


def run():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("SLURM_JOB_ID")
    ring = fixture()
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert all(sha(f) == h for f, h in p["sources"].items())
    cohort, _ = original.checked()
    assert cohort["identity_sha256"] == p["cohort"]
    train, held = (load(cohort, split, path) for split, path in gallery.FEATURES.items())
    assert len(set(train["episode"])) == 148 and len(set(held["episode"])) == 24
    assert not (set(train["episode"]) & set(held["episode"])) and len(held["rows"]) == 47
    supports = [r["views"]["wrist_image"]["target"]["support"] for r in train["rows"]]
    assert all(s and 0 <= min(s) <= max(s) < 196 for s in supports)
    panels = []
    reference = None
    for scheme in ARMS[:3]:
        scores, neighbors = score(train, held, supports, scheme, ring)
        if reference is None:
            reference = neighbors
        assert neighbors == reference
        panels.append(scores)
    panels.append(np.roll(panels[-1].reshape(-1, 14, 14), gallery.SHIFT, axis=(1, 2)).reshape(-1, 196))
    locations = np.stack([s.argmax(1) for s in panels], axis=1)
    old = read(gallery.BASE / "verified.json")
    assert [r["window"] for r in held["rows"]] == [r["window"] for r in old["rows"]]
    np.testing.assert_array_equal(locations[:, 0], [r["location"]["gallery_only"] for r in old["rows"]])
    errors = 256 * np.linalg.norm(GRID[locations] - held["coords"][:, None], axis=-1)
    scopes = {"all": np.ones(len(errors), dtype=bool)}
    for lo, hi in original.measure.BANDS:
        scopes[f"{lo}_{hi}"] = np.array([r["lead_band"] == [lo, hi] for r in held["rows"]])
    metrics = {name: summarize(errors, held, mask) for name, mask in scopes.items()}
    total = metrics["all"]
    gate = (all(total["local_minus_ci95"][k][1] < 0 for k in ("raw_gallery", "shifted_local_contrast"))
            and total["mean_px"]["local_contrast"] < total["mean_px"]["frame_centered"])
    rows = [dict(window=r["window"], peak=dict(zip(ARMS, locations[i].tolist(), strict=True)),
                 pixel_error=dict(zip(ARMS, errors[i].tolist(), strict=True))) for i, r in enumerate(held["rows"])]
    assert not RESULT.exists()
    write(RESULT, dict(utc=now(), status="completed", job=os.environ["SLURM_JOB_ID"], plan=p["identity_sha256"],
                       qualified=gate, results=metrics, rows=rows, new_rollouts=0, optimizer_updates=0))
    print(metrics, gate, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    freeze() if cli.parse_args().stage == "freeze" else run()
