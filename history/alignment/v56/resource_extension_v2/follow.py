"""Execution-only4h future jobs, retaining the immutable scientific trainer."""
import json
from pathlib import Path
from v33.common import ROOT, digest, sha
from v56 import finish as original


def main():
    base = Path(__file__).resolve().parent
    plan = json.loads((base / 'plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    submit = original.submit
    def with_resource_margin(jobs, key, arguments):
        if 'alignment/v56/train.sbatch' in arguments:
            arguments = ['--time=04:00:00', *arguments]
        return submit(jobs, key, arguments)
    original.submit = with_resource_margin
    original.main()


if __name__ == '__main__':
    main()
