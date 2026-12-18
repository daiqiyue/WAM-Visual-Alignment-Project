"""Cross-fit a current-observation selector for two clean-fitted wrist maps."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write
from v182_joint_object_localization.probe import GRID, predict, ridge, weight_by_episode
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import recover_and_compare as original
from v252_clean_teacher_confidence.probe import fit_maps, load
from v257_clean_target_gallery import screen as gallery


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
ARMS = ("gallery", "ridge", "selected")


def freeze():
    assert not PLAN.exists()
    original.checked()
    corpus = read(gallery.PLAN)
    assert corpus["original_clean_only"]
    files = (Path(__file__), BASE / "SCREEN_CPU.sbatch", gallery.PLAN, original.PLAN, *gallery.FEATURES.values())
    p = dict(utc=now(), original_clean_only=True, no_ood_fit=True, folds=5,
             estimator="episode-out-of-fold prediction of gallery minus ridge target-center distance",
             selection="use ridge iff predicted gallery error minus ridge error is greater than zero",
             inference_inputs="current wrist observation scores, task, proprio, elapsed frame",
             gate="selective readout improves held-out mean pixel error versus always gallery, upper episode-paired interval below zero",
             sources={str(f): sha(f) for f in files})
    p["identity_sha256"] = digest(p)
    write(PLAN, p)
    print(p["identity_sha256"], flush=True)


def paired_maps(train, templates, selector, query):
    states, episodes = (train[k][selector] for k in ("states", "episode"))
    prior, residual = fit_maps(train, selector, query["states"], query["visual"])
    maps = np.array([gallery.retrieve(state, x, states, templates[selector], episodes)[0]
                     for state, x in zip(query["states"], query["visual"], strict=True)])
    return maps, prior + residual


def design(state, a, b):
    def strength(x):
        top = np.sort(x, axis=1)[:, -2:]
        return np.c_[top[:, 1]-top[:, 0], top[:, 1], x.std(axis=1)]
    gap = np.linalg.norm(GRID[a.argmax(1)]-GRID[b.argmax(1)], axis=1)
    return np.c_[state, strength(a), strength(b), gap]


def run():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert p["original_clean_only"] and p["no_ood_fit"] and all(sha(f) == h for f, h in p["sources"].items())
    clean, _ = original.checked()
    train, held = (load(clean, split, path) for split, path in gallery.FEATURES.items())
    fit_ep = train["episode"]
    assert not set(fit_ep) & set(held["episode"])
    tokens = gallery.unit(train["visual"])
    supports = [r["views"]["wrist_image"]["target"]["support"] for r in train["rows"]]
    templates = gallery.unit(np.array([row[s].mean(0) for row, s in zip(tokens, supports, strict=True)]))
    tasks = train["states"][:, :10].argmax(1)
    folds = np.empty(len(fit_ep), dtype=int)
    for task in np.unique(tasks):
        use = tasks == task
        episodes = np.unique(fit_ep[use])
        assert len(episodes) >= 2
        folds[use] = np.searchsorted(episodes, fit_ep[use]) % p["folds"]
    first, second = (np.zeros((len(fit_ep), 196)) for _ in range(2))
    for fold in range(p["folds"]):
        index = folds == fold
        assert not (set(fit_ep[index]) & set(fit_ep[~index]))
        first[index], second[index] = paired_maps(train, templates, ~index, {k: train[k][index] for k in ("states", "visual")})

    def error(scores, xy):
        return 256 * np.linalg.norm(GRID[scores.argmax(1)] - xy, axis=1)

    delta = error(first, train["coords"]) - error(second, train["coords"])
    model = ridge(design(train["states"], first, second), delta[:, None], weight_by_episode(fit_ep), .7)
    a, b = paired_maps(train, templates, np.ones(len(fit_ep), dtype=bool), held)
    choice = predict(design(held["states"], a, b), model).ravel() > 0
    e_gallery, e_ridge = (error(score, held["coords"]) for score in (a, b))
    actual = np.c_[e_gallery, e_ridge, np.where(choice, e_ridge, e_gallery)]
    scopes = {}
    for phase, mask in (("all", np.ones(len(actual), dtype=bool)), *((f"{lo}_{hi}", np.array([r["lead_band"] == [lo, hi] for r in held["rows"]])) for lo, hi in original.measure.BANDS)):
        unique = np.unique(held["episode"][mask])
        avg = np.array([actual[mask & (held["episode"] == e)].mean(0) for e in unique])
        bootstrap = np.random.default_rng(268).integers(0, len(avg), (10000, len(avg)))
        scopes[phase] = dict(episodes=len(avg), windows=int(mask.sum()), mean_px=dict(zip(ARMS, avg.mean(0).tolist(), strict=True)),
                             selection_delta_ci95=np.quantile((avg[:, 2]-avg[:, 0])[bootstrap].mean(1), (.025, .975)).tolist(),
                             ridge_selected=int(choice[mask].sum()))
    proof = BASE / "verified.json"
    assert not proof.exists()
    write(proof, dict(utc=now(), status="completed", plan=p["identity_sha256"], results=scopes,
                      selected_gate=scopes["all"]["selection_delta_ci95"][1] < 0,
                      rows=[dict(window=r["window"], chosen="ridge" if selected else "gallery", px=e.tolist())
                            for r, selected, e in zip(held["rows"], choice, actual, strict=True)], policy_rollouts=0))
    print(scopes, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    freeze() if cli.parse_args().stage == "freeze" else run()
