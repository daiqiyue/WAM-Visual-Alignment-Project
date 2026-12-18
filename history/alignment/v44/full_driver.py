"""Keep the training math; state the full142-window validation protocol accurately."""
import json
from pathlib import Path
import shutil
import sys
from v6 import train as core
from v6.data import Windows
from . import train as original
from .common import BASE, ROOT, digest, sha, write


def execution_plan():
    value = json.loads((BASE / 'execution_plan.json').read_text())
    assert value['identity_sha256'] == digest({k: v for k, v in value.items() if k != 'identity_sha256'})
    for name, expected in value['sources'].items():
        assert sha(ROOT / name) == expected, name
    return value


def main():
    assert '--stage' in sys.argv and sys.argv[sys.argv.index('--stage') + 1].startswith('full')
    identity = execution_plan(); base_write, base_run = core.write, core.run
    assert json.loads((BASE / 'shared_change_verified.json').read_text())['status'] == 'completed'
    assert json.loads((BASE / 'deployment_verified.json').read_text())['status'] == 'completed'

    def accurate_protocol(path, value):
        if path.name == 'protocol.json':
            validation = Windows('validation')
            value.update(validation_indices=list(range(142)), validation_specs=[validation.spec(i) for i in range(142)],
                selection='all71 held-out episodes/two fixed windows; fixed20k endpoint',
                execution_plan_sha256=identity['identity_sha256'])
        base_write(path, value)

    def snapshot_run(args, mode):
        factory = core.Runtime
        def factory_with_snapshot(destination, actual_mode, seed):
            runtime = factory(destination, actual_mode, seed)
            write(Path(destination) / 'execution_plan.json', identity)
            for name in identity['execution_sources']:
                target = Path(destination) / 'source_snapshot_execution' / name
                target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(ROOT / name, target)
            return runtime
        core.Runtime = factory_with_snapshot
        return base_run(args, mode)
    core.write, core.run = accurate_protocol, snapshot_run
    original.main()


if __name__ == '__main__': main()
