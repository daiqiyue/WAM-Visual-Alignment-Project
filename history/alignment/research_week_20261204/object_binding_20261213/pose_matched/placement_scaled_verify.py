"""Verify scaled receiver-margin checkpoints on held-out clean observations."""
from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np

from continue_native import filehash, read, write
from gate import FEATURES, SEEDS
from placement_fit import geometry_metrics, predict, probabilities, window_mapping
from tail import DEST
from visual_fit_cpu import data


def verify(job, support, strong_coordinate):
    import torch

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    prefix = "placement_coords_strong" if strong_coordinate else "placement_margin_scaled"
    folder = DEST / f"{prefix}_{job}"
    receipt = read(folder / "verified.json")
    assert receipt["heads"] == filehash(folder / "heads.pt")
    assert receipt["predictions"] == filehash(folder / "predictions.npz")
    assert receipt["support"] == filehash(support)
    rows, fitting, prior, vision, _, xyz = data(FEATURES)
    meta, selected, specifications = window_mapping(rows, read(support), xyz)
    indices = selected["validation"]
    val = np.flatnonzero(~fitting)
    window = np.searchsorted(val, indices)
    np.testing.assert_array_equal(val[window], indices)
    X = np.c_[prior[~fitting], vision[~fitting]]
    weights = torch.load(folder / "heads.pt", weights_only=True, map_location="cpu")
    coords = []
    with np.load(folder / "predictions.npz", allow_pickle=False) as evidence:
        np.testing.assert_array_equal(evidence["windows"], indices)
        for i, seed in enumerate(SEEDS):
            phase, geom = predict(weights[str(seed)], X)
            raw = geom[window, 0, :2]
            np.testing.assert_array_equal(evidence["phase"][i], phase)
            np.testing.assert_array_equal(evidence["coords"][i], raw)
            coords.append(raw)
    raw = np.asarray(coords)
    probs, margins = probabilities(raw, meta[indices])
    truth = xyz[indices, 0, :2] - xyz[indices, 1, :2]
    result = geometry_metrics(probs, margins, raw, truth, [specifications[i] for i in indices])
    assert result == receipt["comparison"]
    output = dict(parent=filehash(folder / "verified.json"), recovered_models=len(weights),
                  max_abs_coord_diff=0, n_window=len(indices), protected_cases_read=0)
    write(folder / "independent.json", output)
    print(output, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("job", type=int)
    p.add_argument("support", type=Path)
    p.add_argument("--strong-coordinate", action="store_true")
    args = p.parse_args()
    verify(args.job, args.support, args.strong_coordinate)
