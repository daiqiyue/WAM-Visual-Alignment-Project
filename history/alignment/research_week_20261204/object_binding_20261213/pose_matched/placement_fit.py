"""Fit a single receiver-relative representation for coordinates and a decision margin."""
from argparse import ArgumentParser
from collections import defaultdict
import fcntl
import os
from pathlib import Path
from time import monotonic

import numpy as np

from continue_native import ROOT, filehash, read, write
from gate import FEATURES, FIT, SEEDS
from tail import CAP, DEST, TEAM, disk_use
from visual_fit_cpu import BATCH, STEPS, data, episode_weights, metrics, standard


ARMS = ("window_coords", "region_margin")
BASELINE = "relative_location"
WEIGHT = .25
TEMP = .01
RESERVE = 16 * 1024**2


def window_mapping(rows, report, xyz):
    lookup = {(r["task"], r["episode"], r["frame"], tuple(r["role"])): i for i, r in enumerate(rows)}
    assert len(lookup) == len(rows)
    reference = {(r["task"], tuple(r["role"])): r["reference"] for r in report["references"]}
    meta = np.zeros((len(rows), 4), dtype=np.float32)
    selected = {"train": [], "validation": []}
    validation = {}
    for row in report["windows"]:
        role = tuple(row["role"])
        i = lookup[row["task"], row["episode"], row["frame"], role]
        name = row["split"]
        assert rows[i]["split"] == name and not meta[i, 2]
        ref = reference[row["task"], role]
        center, radius = ref["center_m"], ref["radius_m"]
        relative = xyz[i, 0, :2] - xyz[i, 1, :2]
        np.testing.assert_allclose(relative, row["relative_m"], atol=1e-9, rtol=1e-9)
        assert row["inside"] == (np.linalg.norm(relative - center) <= radius)
        meta[i] = (*center, radius, int(row["inside"]))
        selected[name].append(i)
        if name == "validation":
            validation[i] = row
    assert len(selected["train"]) == 711 and len(selected["validation"]) == 160
    return meta, selected, validation


def model(dim):
    from torch import nn

    return nn.Sequential(nn.Linear(dim, 96), nn.GELU()), nn.Linear(96, 2), nn.Linear(96, 6)


def train_model(arm, seed, draws, x, truth, geometry, geom_mu, geom_sd, meta):
    import torch
    from torch.nn import functional as F

    torch.manual_seed(seed)
    body, phase, location = model(x.shape[1])
    parameters = (*body.parameters(), *phase.parameters(), *location.parameters())
    opt = torch.optim.AdamW(parameters, lr=.001, weight_decay=.01)
    X, T, Y, meta = [torch.from_numpy(a) for a in (x, truth, geometry, meta)]
    mean = torch.as_tensor(geom_mu[:2], dtype=torch.float32)
    scale = torch.as_tensor(geom_sd[:2], dtype=torch.float32)
    used = 0
    diagnostic = None
    for indices in draws:
        hidden = body(X[indices])
        coords = location(hidden)
        base = F.binary_cross_entropy_with_logits(phase(hidden), T[indices]) + .25 * F.smooth_l1_loss(coords, Y[indices])
        supervision = meta[indices]
        mask = supervision[:, 2] > 0
        loss = base
        if mask.any():
            checked = supervision[mask]
            normalized = coords[mask, :2]
            if arm == "window_coords":
                extra = F.smooth_l1_loss(normalized, Y[indices[mask.numpy()], :2])
            else:
                point = normalized * scale + mean
                margin = checked[:, 2] - torch.linalg.vector_norm(point - checked[:, :2], dim=1)
                extra = F.binary_cross_entropy_with_logits(margin / TEMP, checked[:, 3])
            loss = base + WEIGHT * extra
            used += int(mask.sum())
            if diagnostic is None:
                grad_base, = torch.autograd.grad(base, coords, retain_graph=True)
                grad_extra, = torch.autograd.grad(WEIGHT * extra, coords, retain_graph=True)
                diagnostic = dict(base_loss=float(base.detach()), extra_loss=float(extra.detach()),
                                  base_coord_gradient_norm=float(grad_base.norm()),
                                  weighted_extra_coord_gradient_norm=float(grad_extra.norm()))
                assert diagnostic["weighted_extra_coord_gradient_norm"] > 0
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    assert used and diagnostic
    weights = {k: v.state_dict() for k, v in zip(("network", "phase", "location"), (body, phase, location), strict=True)}
    return weights, dict(extra_window_exposures=used, first_eligible_step=diagnostic)


def predict(state, inputs):
    import torch

    body, phase, location = model(inputs.shape[1])
    norm = state["normalization"]
    images = torch.from_numpy(((inputs - norm[0].numpy()) / norm[1].numpy()).astype(np.float32))
    for module, name in zip((body, phase, location), ("network", "phase", "location"), strict=True):
        module.load_state_dict(state[name])
    with torch.no_grad():
        hidden = body(images)
        mean, scale = state["geometry_norm"]
        relative = (location(hidden) * scale + mean).numpy().reshape(-1, 2, 3)
        downstream = phase(hidden).sigmoid().numpy()
    return downstream, relative


def probabilities(points, meta):
    margin = meta[:, 2] - np.linalg.norm(points - meta[:, :2], axis=-1)
    prob = (1 + np.exp(-np.clip(margin / TEMP, -80, 80)))**-1
    return prob, margin


def paired_interval(delta, rows):
    groups = defaultdict(lambda: defaultdict(list))
    for d, row in zip(delta, rows, strict=True):
        groups[row["task"]][row["episode"]].append(d)
    rng = np.random.default_rng(20261214)
    groups = [np.array([np.mean(region) for region in cluster.values()]) for cluster in groups.values()]
    draws = [values[rng.integers(len(values), size=(5000, len(values)))] for values in groups]
    return np.quantile(np.concatenate(draws, axis=1).mean(axis=1), [.025, .975]).tolist()


def geometry_metrics(probs, margins, points, truth, specs):
    output = {}
    for name in ("all", "01-16", "17-32"):
        mask = np.array([name == "all" or row["lead_bin"] == name for row in specs])
        rows = [row for row, on in zip(specs, mask, strict=True) if on]
        weights = episode_weights(rows)
        label = np.array([r["inside"] for r in rows])
        decision = probs[:, mask].mean(axis=0) >= .5
        mse = np.mean((probs[:, mask] - label)**2, axis=0)
        squared = dict(
            brier=float(mse @ weights), per_seed_brier=((probs[:, mask] - label)**2 @ weights).tolist(),
            false_inside=int(np.sum(decision & ~label)), false_outside=int(np.sum(~decision & label)),
            relative_xy_cm=float(100 * (np.linalg.norm(points[:, mask] - truth[mask], axis=-1).mean(axis=0) @ weights)),
            margin_mae_cm=float(100 * (np.abs(margins[:, mask] - [r["margin_m"] for r in rows]).mean(axis=0) @ weights)),
        )
        output[name] = dict(windows=len(rows), episodes=len({r["episode"] for r in rows}), **squared)
    return output


def run(lock_path, support_path):
    import torch

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    lock = read(lock_path)
    assert all(filehash(k) == sha for k, sha in lock["sources"].items())
    assert filehash(support_path) == lock["support"] and not lock["protected_cases_read"]
    support = read(support_path)
    assert support["plus_inputs"] == support["protected_cases_read"] == 0
    reference = read(FIT / "verified.json")
    assert reference["heads"] == filehash(FIT / "heads.pt")
    begin = monotonic()
    rows, fit, pose, visual, labels, xyz = data(FEATURES)
    meta, selected, by_index = window_mapping(rows, support, xyz)
    observed = np.flatnonzero(~fit)
    window_idx = np.asarray(selected["validation"])
    assert not fit[window_idx].any() and fit[selected["train"]].all()
    prediction_idx = np.searchsorted(observed, window_idx)
    assert np.array_equal(observed[prediction_idx], window_idx)
    specifications = [by_index[i] for i in window_idx]

    covariates = np.c_[pose, visual]
    val = [r for r in rows if r["split"] == "validation"]
    weight = episode_weights([r for r in rows if r["split"] == "train"])
    x, mean, deviation = standard(covariates, fit, weight, 1e-6)
    geo_targets = xyz.copy()
    geo_targets[:, 0] -= geo_targets[:, 1]
    geo, gm, gs = standard(geo_targets.reshape(len(rows), 6), fit, weight, .001)
    base = torch.load(FIT / "heads.pt", weights_only=True, map_location="cpu")
    with (ROOT / "alignment/v107_action_key_main/storage.lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX)
        before = disk_use(TEAM)
        assert before + RESERVE < CAP
        output = DEST / f'placement_margin_{os.environ["SLURM_JOB_ID"]}'
        output.mkdir()
    models, results, arrays = {}, defaultdict(dict), defaultdict(list)
    for n, seed in enumerate(SEEDS):
        draws = np.random.default_rng(seed).choice(np.flatnonzero(fit), size=(STEPS, BATCH), p=weight)
        for arm in (BASELINE, *ARMS):
            k = f"{seed}/{arm}"
            if arm == BASELINE:
                state = base[k]
                info = {}
            else:
                state, info = train_model(arm, seed, draws, x, labels, geo, gm, gs, meta)
                state.update(normalization=(torch.from_numpy(mean), torch.from_numpy(deviation)),
                             geometry_norm=(torch.from_numpy(gm), torch.from_numpy(gs)), geometry_enabled=True)
                models[k] = state
            phase, geom_pred = predict(state, covariates[~fit])
            if arm == BASELINE:
                with np.load(FIT / "predictions.npz", allow_pickle=False) as original:
                    np.testing.assert_allclose(phase, original[arm][n], atol=2e-7, rtol=1e-6)
            g = geom_pred.copy()
            g[:, 0] += g[:, 1]
            results[arm][seed] = dict(audit=info, full_validation=metrics(val, labels[~fit], phase, g, xyz[~fit]))
            arrays[f"{arm}_coords"].append(geom_pred[prediction_idx, 0, :2])
            arrays[f"{arm}_phase"].append(phase)
            print(arm, seed, info, flush=True)
    statistics = {}
    scored = {}
    for arm in (BASELINE, *ARMS):
        coords = np.asarray(arrays[f"{arm}_coords"])
        estimates, margins = probabilities(coords, meta[window_idx])
        statistics[arm] = geometry_metrics(estimates, margins, coords, geo_targets[window_idx, 0, :2], specifications)
        scored[arm] = (estimates - meta[window_idx, 3])**2
    paired = {k: paired_interval((scored["region_margin"] - scored[k]).mean(axis=0), specifications)
              for k in (BASELINE, "window_coords")}
    heads, predictions = output / "heads.pt", output / "predictions.npz"
    torch.save(models, heads)
    np.savez_compressed(predictions, **arrays, windows=window_idx)
    after = disk_use(TEAM)
    assert after < CAP and sum(p.stat().st_size for p in output.iterdir()) < RESERVE
    report = dict(support=filehash(support_path), lock=filehash(lock_path), heads=filehash(heads),
                  predictions=filehash(predictions), elapsed=monotonic()-begin, storage_before=before,
                  storage_after=after, protected_cases_read=0, plus_inputs=0, policy_updates=0,
                  steps=STEPS, batch=BATCH, seeds=SEEDS, phase=results, geometry=statistics,
                  paired_region_minus_control_brier=paired, comparison_rows=specifications)
    write(output / "verified.json", report)
    print(statistics, paired, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path)
    parser.add_argument("support", type=Path)
    args = parser.parse_args()
    run(args.lock, args.support)
