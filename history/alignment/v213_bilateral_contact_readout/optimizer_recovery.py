"""Retry only the unfinished CPU solve, using the immutable feature receipt."""

from pathlib import Path
import subprocess
import sys

import numpy as np

from v33.common import now, sha, write

from . import spatial, validate


def recover(feature_job, failed_audit):
    base = validate.BASE
    previous = subprocess.check_output(
        ["sacct", "-X", "-j", failed_audit, "-n", "-P", "-o", "JobID,State,ExitCode"],
        text=True,
    ).strip()
    assert previous == f"{failed_audit}|FAILED|1:0"
    failure = base / f"audit-{failed_audit}.log"
    assert "STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT" in failure.read_text()
    assert not (base/"verified.json").exists() and not (base/"contact_readout.npz").exists()
    verified_plan = validate.checked()
    source = base / f"GPU_{feature_job}" / "completed.json"
    solver = spatial.minimize
    receipts = []

    def extend_iteration_limit(objective, initial, *, options, **kwargs):
        assert options["maxiter"] == 160
        result = solver(objective, initial, options={**options, "maxiter": 2000}, **kwargs)
        receipts.append(dict(success=bool(result.success), iterations=int(result.nit),
                             objective=float(result.fun), gradient_max=float(np.abs(result.jac).max())))
        print("CPU_SOLVER_RECOVERY", receipts[-1], flush=True)
        return result

    spatial.minimize = extend_iteration_limit
    validate.run(feature_job)
    assert len(receipts) == 2 and all(v["success"] for v in receipts)
    write(base / "optimizer_recovery_verified.json", dict(
        utc=now(), feature_job=feature_job, failed_cpu_job=failed_audit, plan=verified_plan["identity_sha256"],
        failure_sha256=sha(failure), feature_receipt_sha256=sha(source),
        result_sha256=sha(base/"verified.json"), solver_maxiter_before=160, solver_maxiter_after=2000,
        solve_results=receipts, unchanged_data_objective_and_metrics=True,
        additional_gpu_jobs=0, additional_policy_updates=0,
        recovery_code_sha256=sha(Path(__file__)),
    ))


if __name__ == "__main__":
    recover(*sys.argv[1:])
