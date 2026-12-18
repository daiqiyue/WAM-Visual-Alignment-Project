"""Test whether recovered, wrist-relative object geometry identifies held roles."""

from argparse import ArgumentParser
from collections import defaultdict
import fcntl
import os
from pathlib import Path
import subprocess

import numpy as np

from continue_native import filehash, write
from evaluate import COORDS, HERE
from gate import ASSETS, FEATURES, ROOT, SEEDS, TEAM
from placement_fit import predict
from restart_registry import read
from visual_fit_cpu import average_precision, data, episode_weights, standard


ARMS = ("pose", "geometry", "vision", "both")
STEPS = 500
BATCH = 96
RECALL = 0.95
LOCK = HERE / "grasp_fit_lock.json"
DATA = HERE / "grasp_support.json"


def model(dim):
    from torch import nn
    return nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, 1))


def make_inputs():
    import torch
    from scipy.spatial.transform import Rotation

    original, training, cues, visual, _, _ = data(FEATURES)
    key = lambda r: (r["episode"], r["frame"], tuple(r["role"]))
    registry = {key(r): i for i, r in enumerate(original)}
    cases = read(DATA)
    assert cases["protected_cases_read"] == 0 and cases["original_clean_only"]
    records = cases["rows"]
    order = np.array([registry[key(r)] for r in records])
    assert len(np.unique(order)) == len(records)
    fit = training[order]
    assert np.array_equal(fit, [r["split"] == "train" for r in records])
    role_pose = cues[order]
    stereo = visual[order]
    metadata = np.c_[role_pose, np.asarray([r["closed"] for r in records]) / 32.]
    receipt = read(COORDS / "verified.json")
    assert filehash(COORDS / "heads.pt") == receipt["heads"]
    assert read(COORDS / "independent.json")["parent"] == filehash(COORDS / "verified.json")
    checkpoint = torch.load(COORDS / "heads.pt", weights_only=True, map_location="cpu")
    values = np.c_[role_pose, stereo]
    points = np.mean([predict(checkpoint[str(seed)], values)[1] for seed in SEEDS], axis=0)
    item = points[:, 0, :] + points[:, 1, :]
    rotation = Rotation.from_rotvec(role_pose[:, 3:6])
    gripper_relative = rotation.apply(item - role_pose[:, :3], inverse=True)
    geometry = np.c_[gripper_relative, points[:, 0, :]]
    inputs = {"pose": metadata, "geometry": np.c_[metadata, geometry], "vision": np.c_[metadata, stereo],
              "both": np.c_[metadata, geometry, stereo]}
    assert all(np.isfinite(x).all() for x in inputs.values())
    truth = np.asarray([r["held"] for r in records])
    return records, fit, truth, inputs


def fit_model(data, labels, train, weights, draws, seed):
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits

    torch.manual_seed(seed)
    raw, mean, scale = standard(data, train, weights, 1e-6)
    x = torch.from_numpy(raw)
    target = torch.from_numpy(labels.astype(np.float32))
    network = model(x.shape[1])
    opt = torch.optim.AdamW(network.parameters(), lr=.001, weight_decay=.01)
    for indices in draws:
        err = binary_cross_entropy_with_logits(network(x[indices])[:, 0], target[indices])
        opt.zero_grad(set_to_none=True)
        err.backward()
        opt.step()
    state = dict(network=network.state_dict(), center=torch.from_numpy(mean), scale=torch.from_numpy(scale))
    return state, predict_model(state, data)


def predict_model(state, data):
    import torch

    normalized = ((data - state["center"].numpy()) / state["scale"].numpy()).astype(np.float32)
    body = model(normalized.shape[1])
    body.load_state_dict(state["network"])
    with torch.inference_mode():
        return body(torch.from_numpy(normalized))[:, 0].sigmoid().numpy()


def cutoff(prob, label, weights):
    positive = np.flatnonzero(label)
    order = positive[np.argsort(prob[positive], kind="stable")]
    scaled = np.cumsum(weights[order]) / weights[order].sum()
    return float(prob[order[np.searchsorted(scaled, 1 - RECALL, side="right")]])


def metrics(rows, probs, labels, threshold):
    w = episode_weights(rows)
    accept = probs >= threshold
    positive = float(w[labels].sum())
    negative = float(w[~labels].sum())
    return dict(rows=len(rows), episodes=len({r["episode"] for r in rows}),
                brier=float(np.average((probs - labels) ** 2, weights=w)),
                ap=average_precision(labels, probs, w),
                recall=float(w[accept & labels].sum() / positive),
                false_authorization=float(w[accept & ~labels].sum() / negative),
                raw_false_authorizations=int(sum(accept & ~labels)), raw_missed_held=int(sum(~accept & labels)))


def summarize(rows, fit, truth, values):
    original = [r for r, keep in zip(rows, fit, strict=True) if keep]
    w = episode_weights(original)
    val = [r for r, keep in zip(rows, fit, strict=True) if not keep]
    near = np.asarray([r["near_opening"] for r in val])
    keys = defaultdict(list)
    for i, row in enumerate(val):
        keys[row["episode"], row["frame"]].append(i)
    by_arm = {}
    held = truth[~fit]
    hard = [i for i, row in enumerate(val) if row["other_held"] and not held[i]]
    for arm in ARMS:
        all_probs = np.asarray(values[arm]).mean(axis=0)
        p = all_probs[~fit]
        gate = cutoff(all_probs[fit], truth[fit], w)
        result = {"threshold": gate, "closed": metrics(val, p, held, gate),
                  "preopening": metrics([r for r, keep in zip(val, near, strict=True) if keep], p[near], held[near], gate)}
        pairs = []
        for (episode, _), ids in keys.items():
            for pos in (i for i in ids if held[i]):
                for neg in (i for i in ids if not held[i] and val[i]["other_held"]):
                    if val[pos]["role"][1] != val[neg]["role"][1]:
                        pairs.append(dict(episode=episode, correct=float(p[pos] > p[neg]) + .5 * float(p[pos] == p[neg])))
        wpair = episode_weights(pairs)
        result["same_observation_role_pair"] = dict(pairs=len(pairs), episodes=len({r["episode"] for r in pairs}),
                                                    ordering=float(np.dot(wpair, [r["correct"] for r in pairs])))
        result["other_held_negative"] = dict(rows=len(hard), episodes=len({val[i]["episode"] for i in hard}),
                                            false_authorization=float(np.dot(episode_weights([val[i] for i in hard]),
                                                                             p[hard] >= gate)))
        by_arm[arm] = result
    return by_arm


def run(job):
    import torch

    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    lock = read(LOCK)
    assert all(filehash(p) == h for p, h in lock["sources"].items())
    rows, fit, truth, inputs = make_inputs()
    training = np.flatnonzero(fit)
    weights = episode_weights([r for i, r in enumerate(rows) if fit[i]])
    assert len(weights) == len(training)
    models, values = {}, defaultdict(list)
    for seed in SEEDS:
        draw = np.random.default_rng(seed).choice(training, size=(STEPS, BATCH), p=weights)
        for arm in ARMS:
            m, p = fit_model(inputs[arm], truth, fit, weights, draw, seed)
            models[f"{seed}/{arm}"] = m
            values[arm].append(p)
        print("TRAINED", seed, flush=True)
    report = summarize(rows, fit, truth, values)
    print(report, flush=True)
    destination = ASSETS / f"preopening_role_contact_{job}"
    with (ROOT / "alignment/v107_action_key_main/storage.lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX)
        size = lambda: int(subprocess.check_output(["du", "-sx", "-B1", str(TEAM)], text=True).split()[0])
        before = size()
        assert before + 8 * 1024**2 < 400_000_000_000
        destination.mkdir()
        torch.save(models, destination / "heads.pt")
        np.savez_compressed(destination / "predictions.npz", **values)
        after = size()
        assert after < 400_000_000_000
    write(destination / "verified.json", dict(lock=filehash(LOCK), support=filehash(DATA), protected_cases_read=0,
                                               seeds=list(SEEDS), updates=STEPS, before=before, after=after,
                                               heads=filehash(destination / "heads.pt"), metrics=report,
                                               predictions=filehash(destination / "predictions.npz")))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("job")
    run(p.parse_args().job)
