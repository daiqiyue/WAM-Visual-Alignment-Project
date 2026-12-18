"""Learn a clean next-object ranking signal from within-frame object negatives."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v182_joint_object_localization.probe import GRID, predict, ridge, weight_by_episode
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import measure, recover_and_compare as source


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
METHODS = ("proprio_task_prior", "native_rank", "dinov2_rank", "native_shifted", "dinov2_shifted")
PENALTY = .02


def freeze():
    assert not PLAN.exists()
    original, parent = source.checked()
    files = (Path(__file__), BASE / "RANK_CPU.sbatch", measure.PLAN, source.PLAN)
    p = dict(utc=now(), original=original["identity_sha256"], matched_extraction=parent["identity_sha256"],
             inputs="current RGB features, task index; matched geometry prior also uses current proprio and elapsed frame",
             labels="same-frame support tiles of next verified object and each separate other visible registered object",
             train_only_fit=True, original_clean_only=True, methods=METHODS, regularization=PENALTY,
             optical_shift=[5,7], one_cell_px=256/14,
             primary="episode-balanced fraction preferring target to an actual disjoint registered object",
             secondary="free-grid point error overall and where the independent geometry prior misses by one native cell",
             ranking_score="mean patch logits over each region; no region coordinates provided to patch scorer",
             files={str(f): sha(f) for f in files})
    p["identity_sha256"] = digest(p)
    write(PLAN, p)
    print(p["identity_sha256"], flush=True)


def design(features, task):
    bias = np.zeros((len(features), 196, 10, 64), dtype=np.float32)
    bias[np.arange(len(task)), :, task] = .5 * features
    return np.concatenate([features, bias.reshape(len(features), 196, 640)], axis=-1)


def cases(rows, camera):
    entries = []
    for i, record in enumerate(rows):
        regions = record["views"][camera]
        target = set(regions["target"]["support"])
        for name, other in sorted(regions["other"].items()):
            support = set(other["support"])
            pos, neg = sorted(target - support), sorted(support - target)
            if pos and neg:
                entries.append((i, record["window"]["episode_index"], name, pos, neg))
    return entries


def fit(features, entries):
    episodes = Counter(ep for _, ep, _, _, _ in entries)
    assert len(episodes) >= 15
    delta = np.array([features[i, positive].mean(0) - features[i, negative].mean(0)
                      for i, _, _, positive, negative in entries], dtype=np.float64)
    weights = np.array([1 / episodes[ep] for _, ep, _, _, _ in entries])
    weights /= weights.sum()

    def objective(coef):
        margin = delta @ coef
        loss = weights @ np.logaddexp(0., -margin) + PENALTY * (coef @ coef) / 2
        grad = delta.T @ (-weights * expit(-margin)) + PENALTY * coef
        return loss, grad

    initial = np.zeros(delta.shape[-1])
    result = minimize(objective, initial, jac=True, method="L-BFGS-B", options={"maxiter": 200, "gtol": 1e-8})
    assert result.success and result.fun < objective(initial)[0] and np.isfinite(result.x).all()
    return result.x, dict(episodes=len(episodes), pairs=len(entries), loss=float(result.fun),
                          initial_loss=float(objective(initial)[0]), max_abs_gradient=float(np.abs(result.jac).max()))


def by_episode(values, episodes):
    episode_values = defaultdict(list)
    for ep, row in zip(episodes, values, strict=True):
        episode_values[int(ep)].append(row)
    if not episode_values:
        return dict(episodes=0, cases=0)
    paired = np.array([np.mean(episode_values[ep], axis=0) for ep in sorted(episode_values)])
    draws = np.random.default_rng(247).integers(0, len(paired), (10000, len(paired)))
    return dict(episodes=len(paired), cases=len(values), mean=dict(zip(METHODS, paired.mean(0).tolist(), strict=True)),
                delta_against_prior95={k:np.quantile((paired[:, i] - paired[:, 0])[draws].mean(1), (.025,.975)).tolist()
                                       for i, k in enumerate(METHODS) if i})


def verify_view(camera, original, archives):
    k = measure.CAMERAS.index(camera)
    rows, data = {}, {}
    for split in measure.SPLITS:
        ids = [i for i, r in enumerate(original["rows"][split]) if camera in r["views"]]
        rows[split] = [original["rows"][split][i] for i in ids]
        data[split] = {n: a[ids] if n == "states" else a[ids, k].astype(np.float32)
                       for n, a in archives[split].items()}
    train, val = (rows[s] for s in measure.SPLITS)
    ep, vp = (np.array([r["window"]["episode_index"] for r in t]) for t in (train, val))
    assert not set(ep) & set(vp)
    coords, target = (np.array([r["views"][camera]["target"]["center"] for r in t]) for t in (train, val))
    dist = np.square(coords[:, None] - GRID).sum(-1)
    soft = np.exp(-dist / (2 * (.65 / 14)**2))
    baseline = predict(data["validation"]["states"], ridge(data["train"]["states"], soft, weight_by_episode(ep), .1))
    entries = cases(train, camera)
    pred = {"proprio_task_prior": baseline}
    training = {}
    for name in source.SOURCES:
        task, validation_task = [np.array([r["window"]["task_index"] for r in t]) for t in (train, val)]
        coef, training[name] = fit(design(data["train"][name], task), entries)
        score = design(data["validation"][name], validation_task) @ coef
        pred[f"{name}_rank"] = score
        pred[f"{name}_shifted"] = np.roll(score.reshape(-1,14,14), (5,7), axis=(1,2)).reshape(-1,196)
    scores = np.stack([pred[k] for k in METHODS], axis=-1)
    v_entries = cases(val, camera)
    margins = np.array([scores[i, pos].mean(0) - scores[i, neg].mean(0) for i, _, _, pos, neg in v_entries])
    hits = (margins > 0) + .5 * (margins == 0)
    errors = 256 * np.linalg.norm(GRID[scores.argmax(axis=1)] - target[:, None], axis=-1)
    missed = errors[:, 0] > 256 / 14
    return dict(fit=training, real_object_ranking=by_episode(hits, [e[1] for e in v_entries]),
                free_grid_error_px=by_episode(errors, vp), prior_miss_free_grid_error_px=by_episode(errors[missed], vp[missed]))


def run(gpu, audit):
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k != "identity_sha256"})
    assert p["train_only_fit"] and all(sha(f) == h for f, h in p["files"].items())
    original, parent = source.checked()
    source_file = source.BASE / "verified_comparison.json"
    report = read(source_file)
    assert p["original"] == original["identity_sha256"] and p["matched_extraction"] == parent["identity_sha256"] == report["plan"]
    assert report["status"] == "completed" and report["original_clean_only"]
    slurm_done(gpu)
    slurm_done(audit)
    stats = source.BASE / f"comparison_GPU_{gpu}" / "completed.json"
    assert sha(stats) == report["source_sha256"]
    receipt = read(stats)
    archive = {}
    for split in measure.SPLITS:
        file = stats.with_name(f"{split}.npz")
        assert sha(file) == receipt["sources"][str(file)]
        with np.load(file, allow_pickle=False) as d:
            archive[split] = {name:d[name] for name in ("states", *source.SOURCES)}
    results = {view: verify_view(view, original, archive) for view in measure.CAMERAS}
    result = BASE / "verified.json"
    assert not result.exists()
    write(result, dict(utc=now(), status="completed", original_clean_only=True, plan=p["identity_sha256"],
                       frozen_feature_audit=sha(source_file), results=results, new_policy_updates=0, plus_rollouts=0))
    print(results, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    cli.add_argument("gpu", nargs="?")
    cli.add_argument("audit", nargs="?")
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        run(args.gpu, args.audit)
