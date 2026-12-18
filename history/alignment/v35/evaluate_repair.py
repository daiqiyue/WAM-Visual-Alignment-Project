"""Use the same IPC-only repair with the candidate's locked evaluator."""
import os
from pathlib import Path
import shutil
from v34.evaluate_repair import Policy, install
from v33.common import now, sha, write
from v34.evaluation_claim import from_cli
from . import evaluate


def main():
    directory = evaluate.BASE / 'infrastructure_executions' / os.environ['SLURM_JOB_ID'] / 'evaluation_adapter'
    directory.mkdir(parents=True, exist_ok=False)
    source = Path(__file__)
    shutil.copyfile(source, directory / source.name)
    shutil.copyfile(Path(__file__).parents[1] / 'v34/evaluation_claim.py', directory / 'evaluation_claim.py')
    write(directory / 'execution.json', dict(utc=now(), source_sha256=sha(source),
        scope='IPC preflight repair with original paired trial guards'))
    with from_cli(evaluate.BASE):
        install()
        evaluate.Policy = Policy
        evaluate.main()


if __name__ == '__main__':
    main()
