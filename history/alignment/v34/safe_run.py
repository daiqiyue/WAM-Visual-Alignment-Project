"""Install the capacity-check repair before importing an execution entry point."""
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from . import common
from .safe_storage import storage_check

MODULES = {'train', 'recover_train', 'evaluate', 'evaluate_repair', 'advance', 'analyze_training',
           'analyze_evaluation', 'verify_training', 'accounting'}


def main():
    module = sys.argv.pop(1)
    assert module in MODULES
    common.storage_check = storage_check
    if os.environ.get('SLURM_JOB_ID'):
        directory = common.BASE / 'infrastructure_executions' / os.environ['SLURM_JOB_ID']
        if module in {'advance', 'analyze_training', 'analyze_evaluation', 'verify_training', 'accounting'}:
            # CPU helpers share the controller allocation and run repeatedly.
            directory = directory / f'{module}-{time.time_ns()}'
        directory.mkdir(parents=True, exist_ok=False)
        sources = [Path(__file__), Path(__file__).with_name('safe_storage.py')]
        if module == 'advance':
            sources.extend(Path(__file__).with_name(name) for name in
                           ['advance.py', 'pairing_recovery.py', 'submit_ready.py', 'submit_evaluation.py'])
        if module == 'evaluate_repair':
            sources.append(Path(__file__).with_name('evaluate_repair.py'))
            sources.append(Path(__file__).with_name('evaluation_claim.py'))
        for source in sources:
            shutil.copyfile(source, directory / source.name)
        common.write(directory / 'execution.json', dict(utc=common.now(), module=module,
            argv=sys.argv[1:], sources={str(source): common.sha(source) for source in sources},
            repair='retry complete du after disappearing atomic temporary files',
            training_plan_sha256=common.load_plan('training_plan.json')['identity_sha256']))
    importlib.import_module('v34.' + module).main()


if __name__ == '__main__':
    main()
