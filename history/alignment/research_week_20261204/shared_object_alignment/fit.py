"""Fit shared visual evidence with fixed task-specific landmark priors."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from ..camera_geometry_gate.qualify import ALIGN, read, sha, write
from ..grasp_offset_transfer.visual_fit import load_calibration
from ..late_landmarks import fit as late
from ..local_grasp_likelihood.geometry import predict, target_density
from ..residual_goal_readout.extract import KNOWN_VALIDATION, SCENE
from ..scene_visual.vision import features


HERE = Path(__file__).resolve().parent
LOCK = HERE / "lock.json"
ARMS = ("initial_anchor", "current_original_head", "task_only", "shared_asset")


def asset_name(name):
    return re.sub(r"_\d+$", "", name)


def weights_for(rows):
    frequency = Counter((r["task"], r["episode"]) for r in rows)
    per_task = Counter(task for task, _ in frequency)
    return np.array([1 / (len(per_task) * per_task[r["task"]] * frequency[r["task"], r["episode"]])
                     for r in rows])


def fit_filter(rows):
    sample_weight = weights_for(rows)
    x = np.stack([r["design"] for r in rows])
    y = np.stack([r["density"] for r in rows])
    log_prior = np.log(np.stack([r["prior"] for r in rows]))
    centered = x - x.mean(axis=1, keepdims=True)
    scale = np.maximum(np.sqrt(np.einsum("n,nk->k", sample_weight, np.square(centered).mean(axis=1))), 1e-5)
    design = centered / scale

    def objective(coef):
        scores = design @ coef + log_prior
        error = (softmax(scores, axis=1) - y) * sample_weight[:, None]
        loss = sample_weight @ (logsumexp(scores, axis=1) - (y * scores).sum(axis=1)) + .015 * (coef @ coef)
        grad = np.einsum("nc,ncd->d", error, design) + .03 * coef
        return loss, grad

    np.testing.assert_allclose(sample_weight.sum(), 1.)
    fit = minimize(objective, np.zeros(design.shape[-1]), jac=True, method="L-BFGS-B",
                   options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 300})
    assert fit.success and np.max(np.abs(fit.jac)) < 2e-5, fit.message
    return dict(weights=fit.x.tolist(), scale=scale.tolist(), iterations=int(fit.nit))


def collect():
    clean = late.locked()
    heads = read(SCENE)
    geometry = load_calibration()
    samples, sources = [], {str(late.LOCK): sha(late.LOCK), str(SCENE): sha(SCENE),
                            str(KNOWN_VALIDATION): sha(KNOWN_VALIDATION)}
    for task in range(10):
        rows, grids, receipt = late.load(task, clean)
        sources[str(receipt)] = sha(receipt)
        for i, row in enumerate(rows):
            for index, head in enumerate(heads[str(task)]):
                role = head["name"]
                if role not in row["targets"] or head["fixed"]:
                    continue
                points, prior = np.array(head["points"]), np.array(head["prior"])
                target = np.asarray(row["targets"][role])
                design = features(grids[i].astype(np.float32), np.asarray(row["pose"]), geometry[task], points)
                samples.append(dict(task=task, role=role, asset=asset_name(role), index=index,
                                    episode=row["episode"], frame=row["frame"], split=row["split"], stage=row["stage"],
                                    target=target, points=points, prior=prior, design=design,
                                    density=target_density(points, target[None])[0], original=head["dino"]))
    return samples, sources


def summarize(rows):
    if not rows:
        return None
    episodes = defaultdict(list)
    for r in rows:
        episodes[r["episode"]].append(r)
    result = {}
    for arm in ARMS:
        errors = [np.array([r["error_cm"][arm] for r in e]) for e in episodes.values()]
        result[arm] = dict(mean_cm=float(np.mean([e.mean() for e in errors])),
                           inside_2cm=float(np.mean([(e <= 2).mean() for e in errors])))
    return dict(episodes=len(episodes), observations=len(rows), heads=result)


def delta_interval(rows):
    by_task_episode = defaultdict(lambda: defaultdict(list))
    for r in rows:
        errors = r["error_cm"]
        by_task_episode[r["task"]][r["episode"]].append(errors["shared_asset"] - errors["task_only"])
    tasks = sorted(by_task_episode)
    episodes = [np.asarray([np.mean(r) for r in by_task_episode[t].values()]) for t in tasks]
    sums, counts = np.array([es.sum() for es in episodes]), np.array([len(es) for es in episodes])
    draws = np.random.default_rng(61207).integers(len(tasks), size=(20_000, len(tasks)))
    return np.quantile(sums[draws].sum(axis=1) / counts[draws].sum(axis=1), [.025, .975]).tolist()


def freeze():
    receipt = late.HERE / "fit_CPU_7607368/verified.json"
    evidence = read(receipt)
    assert evidence["plus_training_inputs"] == evidence["policy_rollouts"] == 0
    assert evidence["tasks"] == list(range(10)) and evidence["lock"] == sha(late.LOCK)
    sources = [receipt, late.LOCK, SCENE, KNOWN_VALIDATION, ALIGN/"v142_projected_grasp/completed.json",
               ALIGN.parent/"dataset_split_v3.json", Path(__file__), HERE/"protocol.md", HERE/"CPU.sbatch"]
    write(LOCK, dict(sources={str(p): sha(p) for p in sources}, task_receipts=evidence["sources"],
                     plus_training_inputs=0, policy_rollouts=0, mode="existing original clean early and partial observations"))


def run(out):
    config = read(LOCK)
    assert config["plus_training_inputs"] == config["policy_rollouts"] == 0
    assert all(sha(Path(p)) == h for p, h in {**config["sources"], **config["task_receipts"]}.items())
    samples, sources = collect()
    assert all(sources[p] == h for p,h in config["task_receipts"].items())
    source = defaultdict(list)
    by_asset_task = defaultdict(set)
    for r in samples:
        if r["split"] == "train":
            source[r["task"], r["role"]].append(r)
            by_asset_task[r["asset"], r["task"]].add(r["episode"])
    shared_tasks = defaultdict(set)
    for (asset, task), episodes in by_asset_task.items():
        if len(episodes) >= 10:
            shared_tasks[asset].add(task)
    pooled = defaultdict(list)
    for rows in source.values():
        asset, task = rows[0]["asset"], rows[0]["task"]
        if len(shared_tasks[asset]) >= 2 and task in shared_tasks[asset]:
            pooled[asset].extend(rows)
    per_task = {key: fit_filter(rows) for key, rows in source.items()}
    shared = {asset: fit_filter(rows) for asset, rows in pooled.items()}
    coverage = {a: {str(t): len(by_asset_task[a, t]) for t in sorted(shared_tasks[a])} for a in sorted(shared)}

    anchors = read(KNOWN_VALIDATION)
    validation = []
    for r in samples:
        if r["split"] != "validation":
            continue
        key = r["task"], r["role"]
        asset = r["asset"]
        do_share = asset in shared and r["task"] in shared_tasks[asset]
        use = partial(predict, r["design"], r["prior"])
        original = use(r["original"]) @ r["points"]
        task_only = use(per_task.get(key, r["original"])) @ r["points"]
        paired = use(shared[asset]) @ r["points"] if do_share else task_only
        first = anchors[str(r["episode"])]
        assert r["task"] == first["task"]
        centers = (np.asarray(first["dino"][r["index"]]), original, task_only, paired)
        errors = {a: float(100 * np.linalg.norm(p[:2] - r["target"][:2])) for a,p in zip(ARMS, centers, strict=True)}
        validation.append(dict(task=r["task"], episode=r["episode"], frame=r["frame"], stage=r["stage"],
                               role=r["role"], shared=do_share, error_cm=errors,
                               target_xy=r["target"][:2].tolist(), predicted_xy={a:p[:2].tolist()
                                       for a,p in zip(ARMS,centers,strict=True)}))
    candidate = [r for r in validation if r["shared"]]
    assert candidate
    result = {"shared_targets": summarize(candidate), "all_targets": summarize(validation),
              "early_shared": summarize([r for r in candidate if r["stage"] == "early"]),
              "partial_shared": summarize([r for r in candidate if r["stage"] == "partial"])}
    means = {g:{a:result[g]["heads"][a]["mean_cm"] for a in ARMS} for g in ("shared_targets","all_targets")}
    swing = {g: v["shared_asset"] - v["task_only"] for g,v in means.items()}
    passed = swing["shared_targets"] <= -.10 and swing["all_targets"] <= .02
    out.mkdir()
    write(out/"models.json", dict(per_task={f"{t}/{name}":v for (t,name),v in per_task.items()}, shared=shared, coverage=coverage))
    write(out/"validation.json", validation)
    write(out/"verified.json", dict(lock=sha(LOCK), sources=sources, new_inputs=0, plus_training_inputs=0,
          policy_rollouts=0, coverage=coverage, metrics=result, delta_cm=swing, passed_clean_screen=passed,
          interval_shared_cm=delta_interval(candidate), models=sha(out/"models.json"), validation=sha(out/"validation.json")))
    print("Shared clean asset readout", coverage, result, swing, passed, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "run"))
    p.add_argument("out", type=Path, nargs="?")
    args = p.parse_args()
    freeze() if args.mode == "freeze" else run(args.out)
