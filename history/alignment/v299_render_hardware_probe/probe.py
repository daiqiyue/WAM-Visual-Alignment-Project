"""Check exact canonical rendering on an actual Slurm GPU before deploying policies."""

import os
from pathlib import Path

from v33.common import allocation, now, sha, write
from v94_parallel_predictive_evaluation.reset_probe import run
from v121_adapter_interpolation import evaluation as reference

BASE = Path(__file__).resolve().parent


def main():
    node=allocation()
    manifest,protocol=reference.checked()
    job=os.environ["SLURM_JOB_ID"]
    result=run(BASE/f"GPU_{job}"/"reset",protocol)
    assert result["GPU_job"]==job and result["policy_actions"]==result["new_rollouts"]==0
    assert len(result["rows"])==4 and result["all_four_exact"]
    write(BASE/f"verified_{job}.json",dict(utc=now(),node=node["NodeList"],gpu=os.environ["SLURM_JOB_GPUS"],
          probe_job=job,protocol=protocol["identity_sha256"],only_canonical_zero_action=True,
          manifest=manifest["case_ids"][:20],source_sha256=sha(BASE/f"GPU_{job}"/"reset/completed.json")))


if __name__=="__main__":
    main()
