"""Independent, source-pinned repair; original experiment files stay immutable."""
import importlib
import json
import subprocess
import sys
from . import common


def execution_plan():
    value = json.loads((common.BASE / 'execution_plan_v2.json').read_text())
    assert value['identity_sha256'] == common.digest({k:v for k,v in value.items() if k != 'identity_sha256'})
    for name, expected in value['sources'].items():
        assert common.sha(common.ROOT / name) == expected, name
    return value


def install():
    execution_plan()
    from .restore_contract_v2 import location
    common.location = location
    from . import train, train_restore_v2, full_driver
    train.main = train_restore_v2.main
    full_driver.execution_plan = execution_plan


def main():
    module_name = sys.argv.pop(1)
    allowed = {'train', 'full_driver', 'verify_qualification', 'qualify_shared_change',
               'probe_deployment', 'verify_full', 'analyze_learning', 'prepare_evaluation',
               'finish', 'test_restore_v2'}
    assert module_name in allowed, module_name
    install()
    module = importlib.import_module('v44.' + module_name)
    if module_name == 'finish':
        def run(name, *args):
            if name in allowed:
                command = [module.PYTHON, '-u', '-m', 'v44.entry_v2', name, *args]
            else:
                command = [module.PYTHON, '-u', '-m', 'v44.' + name, *args]
            subprocess.check_call(command)
        module.run = run
    module.main()


if __name__ == '__main__':
    main()
