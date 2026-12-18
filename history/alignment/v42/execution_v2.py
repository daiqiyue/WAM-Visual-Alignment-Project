"""Repair arm/mode bookkeeping without changing the frozen training algorithm."""
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from v33.common import ROOT, digest, sha, write
from . import train as original

BASE = original.BASE


def execution_plan():
    value = json.loads((BASE / 'execution_v2_plan.json').read_text())
    assert value['identity_sha256'] == digest({k: v for k, v in value.items() if k != 'identity_sha256'})
    for name, expected in value['sources'].items():
        assert sha(ROOT / name) == expected, name
    return value


def location(arm, target):
    mode = original.MODES[arm]
    label = 'recovered20016_attempt0' if arm == 'scratch_baseline' and target == 20016 else f'through{target}_attempt1'
    return BASE / 'outputs' / label / mode / 'seed0'


def install():
    original.location = location


def main():
    command = sys.argv.pop(1)
    identity = execution_plan(); install()
    if command == 'train':
        core_run = original.core.run

        def with_execution_snapshot(args, mode):
            factory = original.core.Runtime

            def snapshot(destination, actual_mode, seed):
                runtime = factory(destination, actual_mode, seed)
                write(Path(destination) / 'execution_v2_plan.json', identity)
                for relative in identity['adapter_sources']:
                    target = Path(destination) / 'source_snapshot_execution_v2' / relative
                    target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(ROOT / relative, target)
                return runtime
            original.core.Runtime = snapshot
            return core_run(args, mode)
        original.core.run = with_execution_snapshot
        original.main()
    elif command == 'finish':
        module = importlib.import_module('v42.finish')
        module.run = lambda name, *args: subprocess.check_call([
            str(ROOT / 'phase1/envs/models/bin/python'), '-u', '-m', 'v42.execution_v2', name, *args])
        module.main()
    elif command == 'prepare_evaluation':
        importlib.import_module('v42.prepare_evaluation').main()
        path = BASE / 'evaluation_plan.json'; value = json.loads(path.read_text())
        assert value['identity_sha256'] == digest({k: v for k, v in value.items() if k != 'identity_sha256'})
        archived = BASE / 'evaluation_plan_template_before_execution_binding.json'
        assert not archived.exists(); path.rename(archived)
        value.pop('identity_sha256'); value['execution_v2_plan_sha256'] = identity['identity_sha256']
        value['sources'].update(identity['sources'])
        value['sources']['alignment/v42/execution_v2_plan.json'] = sha(BASE / 'execution_v2_plan.json')
        value['identity_sha256'] = digest(value); write(path, value)
    else:
        assert command in ['verify', 'analyze_learning', 'submit_evaluation', 'analyze_evaluation']
        module = importlib.import_module('v42.' + command)
        module.main()


if __name__ == '__main__':
    main()
