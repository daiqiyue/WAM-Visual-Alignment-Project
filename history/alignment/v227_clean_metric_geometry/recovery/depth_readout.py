"""Measure relative metric depth in archived, action-facing visual token pairs."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write
from v204_local_foreground_alignment import data as visual, fit
from v227_clean_metric_geometry import depth
from v227_clean_metric_geometry.admitted.admitted_depth import BASE, PLAN


CONTRACT = BASE / "readout_contract.json"
VISUAL_PROOF = visual.BASE / "verified.json"
PARTITIONS = ("train", "validation")
MIN_DEPTH_DIFFERENCE = .02
RIDGE = .05


def eligible_keys(plan):
    return {
        (case["replay"]["episode"], int(frame), view): (case["replay"]["split"], task["task"])
        for shard in plan["shards"] for task in shard for case in task["cases"]
        for frame, views in case["frames"].items() for view in views
    }


def frame_key(window, camera):
    return window["episode_index"], window["frame"], visual.VIEWS[camera]


def freeze():
    assert not CONTRACT.exists()
    plan = depth.read(PLAN)
    features = visual.checked()
    proof = depth.read(VISUAL_PROOF)
    assert proof["plan"] == features["identity_sha256"] and proof["original_clean_only"]
    assert all(sha(p) == h for p, h in proof["verified_sources"].items())
    keys = eligible_keys(plan)
    overlap = {}
    for split in PARTITIONS:
        counts = []
        for row in features["rows"][split]:
            window = row["window"]
            for camera, pairs in row["pairs"].items():
                key = frame_key(window, int(camera))
                if key in keys:
                    assert keys[key] == (split, window["task_index"])
                    counts.append((key, len(pairs)))
        overlap[split] = dict(views=len(counts), episodes=len({key[0] for key, _ in counts}),
                              pairs=sum(n for _, n in counts))
    assert all(overlap[split]["episodes"] > 10 for split in PARTITIONS)
    paths = (PLAN, visual.PLAN, VISUAL_PROOF, Path(__file__), Path(__file__).with_name("READOUT_CPU.sbatch"))
    contract = dict(utc=now(), original_clean_only=True, policy_updates=0, new_rollouts=0,
                    depth_plan=plan["identity_sha256"], feature_plan=features["identity_sha256"],
                    target="log camera-Z median(first tile) minus log camera-Z median(second tile)",
                    geometry_control="pair coordinates and constant conditioned on task and camera",
                    visual_control="same geometry plus spatially shifted features",
                    fit_weight="each original training episode has equal total weight",
                    validation_weight="each original validation episode has equal total weight",
                    min_depth_difference_for_sign_accuracy_metres=MIN_DEPTH_DIFFERENCE,
                    ridge=RIDGE, bootstrap_seed=227, bootstrap_draws=10000,
                    planned_overlap=overlap, source_sha256={str(p):sha(p) for p in paths})
    contract["identity_sha256"] = digest(contract)
    write(CONTRACT, contract)
    print("READOUT_CONTRACT", overlap, contract["identity_sha256"], flush=True)


def verified_depth(contract):
    proof = depth.read(BASE/"verified.json")
    assert proof["only_original_clean"] and proof["plan"] == contract["depth_plan"]
    assert proof["policy_updates"] == proof["new_scored_rollouts"] == 0
    labels = {}
    for path, checksum in proof["sources"].items():
        assert sha(path) == checksum
        shard = depth.read(path)
        assert sha(shard["npz"]) == shard["sha256"]
        with np.load(shard["npz"], allow_pickle=False) as archive:
            for row, tile in zip(shard["rows"], archive["depth_quantiles"][:, :, 1], strict=True):
                key = depth.row_key(row)
                assert key not in labels
                labels[key] = row["split"], row["task"], tile
    assert len(labels) == proof["valid_views"]
    return labels


def partition(plan, proof, labels, split, item):
    job, node = proof["jobs"][str(item)]
    sources = fit.read_pairs(plan, split, job, node)
    spec = plan["rows"][split]
    indices = []
    for i, row in enumerate(spec):
        for cam, pairs in row["pairs"].items():
            indices.extend((i, int(cam), p, n) for p, n, _ in pairs)
    selected, z = [], []
    for i, (w, camera, first, second) in enumerate(indices):
        window = spec[w]["window"]
        key = frame_key(window, camera)
        if key not in labels:
            continue
        split_in_depth, task, tile = labels[key]
        assert split_in_depth == split and task == window["task_index"] == sources["task"][i]
        assert camera == sources["camera"][i] and key[0] == sources["episode"][i]
        if np.isfinite(tile[[first,second]]).all():
            selected.append(i)
            z.append(tile[[first, second]])
    z = np.asarray(z).astype(np.float64)
    result = {k: sources[k][selected] for k in ("episode","camera","task","geometry","visual","shifted")}
    condition = np.eye(20)[2*result["task"] + result["camera"]]
    result["geometry"] = np.c_[condition, result["geometry"]]
    result["target"] = np.log(z[:, 0]) - np.log(z[:, 1])
    result["valid_sign"] = abs(z[:, 0] - z[:, 1]) >= MIN_DEPTH_DIFFERENCE
    result["windows"] = len({(indices[i][0],indices[i][1]) for i in selected})
    assert len(selected) and np.isfinite(result["target"]).all()
    return result


def design(part, mode):
    if mode == "geometry":
        return part["geometry"]
    return np.c_[part["geometry"], part[mode]]


def coefficient(x, y, weight):
    mass = weight / weight.sum()
    scale = np.maximum(np.sqrt(mass @ np.square(x)), .025)
    x = x / scale
    gram = x.T @ (mass[:, None] * x) + RIDGE*np.eye(x.shape[1])
    return np.linalg.solve(gram, x.T @ (mass * y)) / scale


def scores(part, predicted, mask, metric):
    target = part["target"]
    episodes = np.unique(part["episode"][mask])
    if not len(episodes):
        return None
    values = {}
    for name, pred in predicted.items():
        error = abs(target-pred) if metric == "mae" else np.where(pred == 0, .5, np.sign(pred) == np.sign(target))
        values[name] = np.asarray([error[mask & (part["episode"] == e)].mean() for e in episodes])
    draws = np.random.default_rng(227).integers(0, len(episodes), size=(10000, len(episodes)))
    bounds = {}
    for name in ("geometry", "shifted"):
        effect = values["visual"] - values[name] if metric == "sign" else values[name] - values["visual"]
        bounds[name] = dict(mean_improvement=float(effect.mean()),
                            episode95=np.quantile(effect[draws].mean(axis=1), [.025,.975]).tolist())
    return dict(episodes=len(episodes), pairs=int(mask.sum()),
                scores={k:float(v.mean()) for k,v in values.items()}, visual_gain=bounds)


def run():
    contract = depth.read(CONTRACT)
    assert contract["identity_sha256"] == digest({k:v for k,v in contract.items() if k != "identity_sha256"})
    assert all(sha(p)==h for p,h in contract["source_sha256"].items())
    labels = verified_depth(contract)
    spec, proof = visual.checked(), depth.read(VISUAL_PROOF)
    train, val = (partition(spec, proof, labels, split, i) for i, split in enumerate(PARTITIONS))
    assert not set(train["episode"]) & set(val["episode"])
    weight = fit.weight_by_episode(train["episode"], np.ones(len(train["target"])))
    pred = {}
    for name in ("geometry", "visual", "shifted"):
        b = coefficient(design(train,name), train["target"], weight)
        pred[name] = design(val, name) @ b
    summary = {}
    for name, mask in (("pooled", np.ones(len(val["target"]), dtype=bool)),
                       ("external", val["camera"] == 0), ("wrist", val["camera"] == 1)):
        summary[name] = dict(mae=scores(val, pred, mask, "mae"),
                             sign=scores(val, pred, mask & val["valid_sign"], "sign"))
    out = BASE / "depth_readout_verified.json"
    assert not out.exists()
    coverage = {split:dict(episodes=len(np.unique(p["episode"])), tasks=np.unique(p["task"]).tolist(),
                           views=p["windows"], pairs=len(p["target"])) for split,p in zip(PARTITIONS,(train,val))}
    write(out, dict(utc=now(), contract=contract["identity_sha256"], original_clean_only=True,
                    depth_proof_sha256=sha(BASE/"verified.json"), coverage=coverage,
                    heldout=summary, policy_updates=0, new_rollouts=0))
    print("DEPTH_READOUT_VERIFIED", coverage, summary, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    {"freeze":freeze, "run":run}[parser.parse_args().stage]()
