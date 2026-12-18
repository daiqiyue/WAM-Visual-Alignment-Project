"""Verify the fixed heatmap objective using curvature-conditioned solver coordinates."""

import sys

import numpy as np
from scipy.optimize import minimize

from v33.common import now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done

from . import spatial, validate


def solve(objective, origin, *, options, **kwargs):
    # The coefficient of raw mask mass can be much smaller than other
    # coefficients. Reparameterization leaves the objective and L2 unchanged.
    eye = np.eye(len(origin))
    step = 1e-7
    curvature = np.column_stack([
        (objective(e*step)[1] - objective(-e*step)[1]) / (2*step)
        for e in eye
    ])
    values, vectors = np.linalg.eigh((curvature + curvature.T) * .5)
    transform = vectors / np.sqrt(np.maximum(values, spatial.L2/2))

    def conditioned(z):
        f, g = objective(transform @ z)
        return f, transform.T @ g

    direction = np.random.default_rng(213).normal(size=len(origin))
    direction /= np.linalg.norm(direction)
    point = direction * .1
    step = 1e-5
    a, b = (conditioned(point + sign*step*direction)[0] for sign in (-1, 1))
    error = abs((b-a)/(2*step) - conditioned(point)[1] @ direction)
    assert error < 1e-7, error
    result = minimize(conditioned, origin, options={**options, "maxiter": 400, "ftol": 1e-14, "gtol": 1e-9},
                      **kwargs)
    gradient = float(np.abs(result.jac).max())
    assert result.success and gradient < 1e-6, (result.message, gradient)
    result["scaled_gradient_max"] = gradient
    result["directional_derivative_error"] = float(error)
    result.x = transform @ result.x
    return result


def run(feature_job, previously_scored):
    slurm_done(feature_job)
    slurm_done(previously_scored)
    p = validate.checked()
    base = validate.BASE
    old = base/"verified.json"
    recovery = validate.read(base/"optimizer_recovery_verified.json")
    source = base/f"GPU_{feature_job}"/"completed.json"
    receipt = validate.read(source)
    assert recovery["result_sha256"] == sha(old)
    assert receipt["plan"] == p["identity_sha256"] and receipt["original_clean_only"]
    t, v = (validate.load(receipt["assets"][k], p["records"][k]) for k in ("train", "validation"))
    trace = []

    def record(*args, **kwargs):
        result = solve(*args, **kwargs)
        trace.append(dict(its=int(result.nit), objective=float(result.fun),
                          gradient=result.scaled_gradient_max, derivative_error=result.directional_derivative_error))
        print("CONDITIONED_FIT", trace[-1], flush=True)
        return result

    spatial.minimize = record
    scores = spatial.compare(t, v, p["records"]["train"], p["records"]["validation"])
    assert len(trace) == 2 and trace[1]["objective"] <= trace[0]["objective"] + 1e-8, trace
    path = base/"conditioned_spatial_verified.json"
    assert not path.exists()
    write(path, dict(utc=now(), plan=p["identity_sha256"], original_clean_only=True, feature_job=feature_job,
                     earlier_result_sha256=sha(old), feature_receipt_sha256=sha(source), objective_unchanged=True,
                     fits=trace, spatial_heatmap=scores, policy_updates=0, new_rollouts=0))
    print(scores, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
