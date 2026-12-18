"""Fit a coordinate control at the stronger observed decision gradient."""
from argparse import ArgumentParser
import fcntl
import os
from pathlib import Path
from time import monotonic

import numpy as np

import placement_fit as fitted
from continue_native import ROOT, filehash, read, write
from gate import FEATURES, SEEDS
from tail import CAP, DEST, TEAM, disk_use
from visual_fit_cpu import BATCH, STEPS, data, episode_weights, metrics, standard


HERE = Path(__file__).resolve().parent


def run(original_job, support, weak_margin_job):
    import torch

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    scale_path = HERE / "placement_strong_lock.json"
    lock = read(scale_path)
    assert lock["implementation_sha256"] == filehash(Path(__file__))
    assert lock["protocol_sha256"] == filehash(HERE / "placement_strong_protocol.md")
    assert lock["original_fit_lock_sha256"] == filehash(HERE / "placement_fit_lock.json")
    assert not lock["weight_selection_uses_validation"]
    original = DEST / f"placement_margin_{original_job}"
    receipt = read(original / "verified.json")
    independent = read(original / "independent.json")
    assert independent["parent"] == filehash(original / "verified.json") and independent["recovered_heads"] == 9
    assert receipt["predictions"] == filehash(original / "predictions.npz") and receipt["support"] == filehash(support)
    for seed in SEEDS:
        original_gradient = {
            arm: receipt["phase"][arm][str(seed)]["audit"]["first_eligible_step"]["weighted_extra_coord_gradient_norm"]
            for arm in fitted.ARMS
        }
        assert original_gradient == lock["initial_gradient_norms"][str(seed)]
    start = monotonic()
    rows, fit, pose, visual, labels, xyz = data(FEATURES)
    meta, selected, by_index = fitted.window_mapping(rows, read(support), xyz)
    kept = np.asarray(selected["validation"])
    specs = [by_index[i] for i in kept]
    assert specs == receipt["comparison_rows"]
    val = [r for r in rows if r["split"] == "validation"]
    val_indices = np.flatnonzero(~fit)
    window = np.searchsorted(val_indices, kept)
    assert np.array_equal(val_indices[window], kept)

    X = np.c_[pose, visual]
    weights = episode_weights([r for r in rows if r["split"] == "train"])
    x, xm, xs = standard(X, fit, weights, 1e-6)
    g = xyz.copy()
    g[:, 0] -= g[:, 1]
    y, ym, ys = standard(g.reshape(len(g), 6), fit, weights, .001)
    with (ROOT / "alignment/v107_action_key_main/storage.lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX)
        before = disk_use(TEAM)
        assert before + fitted.RESERVE < CAP
        path = DEST / f'placement_coords_strong_{os.environ["SLURM_JOB_ID"]}'
        path.mkdir()
    models, phases, coords, train_records = {}, [], [], {}
    for seed in SEEDS:
        original_extra = fitted.WEIGHT
        fitted.WEIGHT = lock["weights_by_seed"][str(seed)]
        try:
            draws = np.random.default_rng(seed).choice(np.flatnonzero(fit), size=(STEPS, BATCH), p=weights)
            state, diagnostic = fitted.train_model("window_coords", seed, draws, x, labels, y, ym, ys, meta)
        finally:
            fitted.WEIGHT = original_extra
        measured = diagnostic["first_eligible_step"]["weighted_extra_coord_gradient_norm"]
        control = lock["initial_gradient_norms"][str(seed)]["region_margin"]
        np.testing.assert_allclose(measured, control, atol=2e-7, rtol=2e-6)
        state.update(normalization=(torch.from_numpy(xm), torch.from_numpy(xs)),
                     geometry_norm=(torch.from_numpy(ym), torch.from_numpy(ys)), geometry_enabled=True)
        models[str(seed)] = state
        phases_seed, loc = fitted.predict(state, X[~fit])
        coords.append(loc[window, 0, :2])
        phases.append(phases_seed)
        loc[:, 0] += loc[:, 1]
        train_records[seed] = dict(gradients=diagnostic, validation_all=metrics(val, labels[~fit], phases_seed, loc, xyz[~fit]))
        print(seed, lock["weights_by_seed"][str(seed)], diagnostic, flush=True)
    points = np.asarray(coords)
    scores, margin = fitted.probabilities(points, meta[kept])
    summary = fitted.geometry_metrics(scores, margin, points, g[kept, 0, :2], specs)
    contrasts = {}
    with np.load(original / "predictions.npz", allow_pickle=False) as prior:
        np.testing.assert_array_equal(prior["windows"], kept)
        for arm in (fitted.BASELINE, *fitted.ARMS):
            control, _ = fitted.probabilities(prior[f"{arm}_coords"], meta[kept])
            loss_diff = ((scores - meta[kept, 3])**2 - (control - meta[kept, 3])**2).mean(0)
            contrasts[arm] = fitted.paired_interval(loss_diff, specs)
    weak = DEST / f"placement_margin_scaled_{weak_margin_job}"
    weak_report = read(weak / "verified.json")
    assert filehash(weak / "verified.json") == read(weak / "independent.json")["parent"]
    assert filehash(weak / "predictions.npz") == weak_report["predictions"]
    with np.load(weak / "predictions.npz", allow_pickle=False) as earlier:
        np.testing.assert_array_equal(earlier["windows"], kept)
        control, _ = fitted.probabilities(earlier["coords"], meta[kept])
        difference = ((scores - meta[kept, 3])**2 - (control - meta[kept, 3])**2).mean(0)
        contrasts["scaled_region_margin"] = fitted.paired_interval(difference, specs)
    head, predictions = path / "heads.pt", path / "predictions.npz"
    torch.save(models, head)
    np.savez_compressed(predictions, coords=points, phase=phases, windows=kept)
    size = disk_use(TEAM)
    assert size < CAP and sum(f.stat().st_size for f in path.iterdir()) < fitted.RESERVE
    report = dict(parent=filehash(original / "verified.json"), support=filehash(support),
                  matched_margin_control=filehash(weak / "verified.json"),
                  experiment_lock=filehash(scale_path), heads=filehash(head), predictions=filehash(predictions),
                  objective_weights=lock["weights_by_seed"], comparison=summary, independent_vs_controls=contrasts,
                  trained_models=train_records, wall_seconds=monotonic()-start, storage_before=before,
                  storage_after=size, protected_cases_read=0, plus_inputs=0, policy_updates=0)
    write(path / "verified.json", report)
    print(summary, contrasts, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("job", type=int)
    p.add_argument("support", type=Path)
    p.add_argument("weak_margin_job", type=int, help="Job containing the low-gradient margin fit")
    a = p.parse_args()
    run(a.job, a.support, a.weak_margin_job)
