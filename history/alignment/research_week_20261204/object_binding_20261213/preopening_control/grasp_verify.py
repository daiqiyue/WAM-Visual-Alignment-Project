"""Restore the clean-only role-contact heads on a separate CPU allocation."""

from argparse import ArgumentParser
import os

import numpy as np

from continue_native import filehash, write
from gate import ASSETS, SEEDS
from grasp_fit import ARMS, DATA, LOCK, make_inputs, predict_model, summarize
from restart_registry import read


def verify(job):
    import torch

    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    target = ASSETS / f"preopening_role_contact_{job}"
    m = read(target / "verified.json")
    assert m["protected_cases_read"] == 0 and m["lock"] == filehash(LOCK) and m["support"] == filehash(DATA)
    assert all(filehash(path) == digest for path, digest in read(LOCK)["sources"].items())
    assert m["heads"] == filehash(target / "heads.pt")
    assert m["predictions"] == filehash(target / "predictions.npz")
    state = torch.load(target / "heads.pt", weights_only=True, map_location="cpu")
    rows, fit, truth, inputs = make_inputs()
    error = 0.0
    with np.load(target / "predictions.npz", allow_pickle=False) as expected:
        for arm in ARMS:
            for i, seed in enumerate(SEEDS):
                score = predict_model(state[f"{seed}/{arm}"], inputs[arm])
                np.testing.assert_allclose(score, expected[arm][i], atol=1e-6, rtol=1e-6)
                error = max(error, float(np.max(np.abs(score - expected[arm][i]))))
        assert summarize(rows, fit, truth, expected) == m["metrics"]
    receipt = dict(parent=filehash(target / "verified.json"), models=len(state), max_abs_error=error,
                   validation_episodes=len({r["episode"] for i, r in enumerate(rows) if not fit[i]}),
                   protected_cases_read=0)
    write(target / "independent.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("job")
    verify(p.parse_args().job)
