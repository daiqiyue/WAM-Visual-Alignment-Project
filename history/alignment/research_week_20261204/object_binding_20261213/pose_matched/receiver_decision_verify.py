"""Verify current-observation pre-opening scores without taking simulator actions."""
from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np

from continue_native import filehash, read, write
from gate import FEATURES, FIRST
from placement_fit import probabilities, window_mapping
from receiver_decision import ReceiverReadout
from tail import DEST
from visual_fit_cpu import data


def verify(support, out):
    import torch

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    coord = DEST / "placement_coords_strong_7737272"
    margin = DEST / "placement_margin_7736915"
    before = torch.get_rng_state()
    receiver = ReceiverReadout(coord, margin, support)
    assert torch.equal(before, torch.get_rng_state())
    rows, fit, pose, visual, _, xyz = data(FEATURES)
    meta, split, _ = window_mapping(rows, read(support), xyz)
    kept = split["validation"]
    assert not fit[kept].any()
    with np.load(coord / "predictions.npz", allow_pickle=False) as a, np.load(margin / "predictions.npz", allow_pickle=False) as b:
        np.testing.assert_array_equal(a["windows"], kept)
        np.testing.assert_array_equal(b["windows"], kept)
        points = a["coords"].mean(0)
        cp, _ = probabilities(a["coords"], meta[kept])
        mp, _ = probabilities(b["region_margin_coords"], meta[kept])
    outputs = []
    worst = 0.
    for n, i in enumerate(kept):
        row = rows[i]
        task = row["task"]
        if task not in receiver.reference or tuple(row["role"]) != FIRST:
            continue
        result = receiver.score_features(np.r_[pose[i], visual[i]], task)
        expected = np.array([cp[:, n].mean(), mp[:, n].mean(), *points[n]])
        measured = np.array([result.coordinate_inside_probability, result.margin_inside_probability,
                             *result.relative_xy_m])
        np.testing.assert_allclose(measured, expected, atol=1e-6, rtol=1e-6)
        worst = max(worst, float(np.abs(expected - measured).max()))
        reference = receiver.reference[task]
        corrected = result.relative_xy_m + result.shortest_horizontal_correction_m
        assert np.linalg.norm(corrected - reference["center_m"]) <= reference["radius_m"] + 1e-9
        outputs.append(dict(episode=row["episode"], frame=row["frame"], task=task, expected=expected.tolist(),
                            actual=measured.tolist(), correction_m=result.shortest_horizontal_correction_m.tolist()))
    assert outputs and torch.equal(before, torch.get_rng_state())
    write(out, dict(inputs_sha256=filehash(support), max_abs_error=worst, rows=len(outputs), exact_rng=True,
                    original_episodes=len({r["episode"] for r in outputs}), values=outputs,
                    use_of_future_observation=0, protected_cases_read=0, physical_commands_executed=0))
    print(f"Matched {len(outputs)} original clean receiver observations, max error {worst:.3g}.", flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("support", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    verify(args.support, args.out)
