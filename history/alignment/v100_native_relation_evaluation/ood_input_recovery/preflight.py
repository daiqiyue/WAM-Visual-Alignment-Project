"""Run original zero-action renderer checks before staging a 21GB model."""
import json
import os
import traceback
from v33.common import write, now
from v100_native_relation_evaluation.common import ASSETS, checked_plan
from v94_parallel_predictive_evaluation.reset_probe import run


def main():
    assert os.environ.get('SLURM_JOB_ID')
    _, protocol = checked_plan()
    out = ASSETS / 'recovery_preflights' / ('GPU_' + os.environ['SLURM_JOB_ID'])
    try:
        result = run(out / 'canonical', protocol)
        write(out / 'completed.json', dict(status='completed_original_strict_preflight',
              utc=now(), GPU_job=os.environ['SLURM_JOB_ID'], result=result,
              policy_actions=0, model_loaded=False))
    except Exception:
        write(out / 'failed.json', dict(status='infrastructure_error_before_model_staging',
              utc=now(), GPU_job=os.environ['SLURM_JOB_ID'], error=traceback.format_exc(),
              policy_actions=0, model_loaded=False, no_policy_failure_imputed=True))
        raise


if __name__ == '__main__':
    main()
