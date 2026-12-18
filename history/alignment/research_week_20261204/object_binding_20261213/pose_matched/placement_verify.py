"""Reload and independently score all saved clean decision-supervision heads."""
from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np

from continue_native import filehash, read, write
from gate import FEATURES, FIT, SEEDS
from placement_fit import ARMS, BASELINE, geometry_metrics, paired_interval, predict, probabilities, window_mapping
from tail import DEST
from visual_fit_cpu import data


def verify(job, support_path):
    import torch

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    path = DEST / f"placement_margin_{job}"
    receipt = read(path / "verified.json")
    assert receipt["heads"] == filehash(path / "heads.pt")
    assert receipt["predictions"] == filehash(path / "predictions.npz")
    assert receipt["support"] == filehash(support_path) and not receipt["plus_inputs"]
    fresh = torch.load(path / "heads.pt", map_location="cpu", weights_only=True)
    baseline = torch.load(FIT / "heads.pt", map_location="cpu", weights_only=True)
    rows, fit, prior, visual, _, xyz = data(FEATURES)
    meta, selected, specifications = window_mapping(rows, read(support_path), xyz)
    kept = selected["validation"]
    val = np.flatnonzero(~fit)
    validation = np.searchsorted(val, kept)
    specs = [specifications[i] for i in kept]
    assert specs == receipt["comparison_rows"] and np.array_equal(val[validation], kept)
    true = xyz[kept, 0, :2] - xyz[kept, 1, :2]
    all_probabilities = {}
    max_abs = 0.
    with np.load(path / "predictions.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["windows"], kept)
        for model in (BASELINE, *ARMS):
            coords = []
            for index, seed in enumerate(SEEDS):
                key = f"{seed}/{model}"
                state = (baseline if model == BASELINE else fresh)[key]
                phase, location = predict(state, np.c_[prior[~fit], visual[~fit]])
                actual = location[validation, 0, :2]
                target = saved[f"{model}_coords"][index]
                np.testing.assert_array_equal(phase, saved[f"{model}_phase"][index])
                np.testing.assert_array_equal(actual, target)
                max_abs = max(max_abs, float(np.abs(actual - target).max()))
                coords.append(actual)
            raw = np.asarray(coords)
            prob, margin = probabilities(raw, meta[kept])
            assert geometry_metrics(prob, margin, raw, true, specs) == receipt["geometry"][model]
            all_probabilities[model] = prob
    for control in (BASELINE, "window_coords"):
        change = ((all_probabilities["region_margin"] - meta[kept, 3])**2 -
                  (all_probabilities[control] - meta[kept, 3])**2).mean(0)
        np.testing.assert_allclose(paired_interval(change, specs),
                                   receipt["paired_region_minus_control_brier"][control], atol=1e-12)
    result = dict(index=job, fitted_models=len(fresh), recovered_heads=len(fresh) + len(SEEDS),
                  max_absolute_coordinate_error=max_abs, held_out_episodes=len({r["episode"] for r in specs}),
                  windows=len(kept), parent=filehash(path / "verified.json"), protected_cases_read=0)
    write(path / "independent.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("job", type=int)
    parser.add_argument("support", type=Path)
    args = parser.parse_args()
    verify(args.job, args.support)
