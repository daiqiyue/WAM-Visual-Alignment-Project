"""Keep the frozen controller and policy; replace only its scheduler parser."""
import json
import os
import subprocess

from v33.common import ROOT, digest, now, sha, write
from . import finish_pilot as original

BASE = ROOT / 'alignment/v36'


def verify():
    plan = json.loads((BASE / 'dispatch_adapter_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for relative, expected in plan['sources'].items():
        assert sha(ROOT / relative) == expected, relative
    return plan


def run(module, *args):
    verify()
    if module == 'submit_evaluation':
        module = 'submit_evaluation_adapter'
    subprocess.check_call([original.PYTHON, '-u', '-m', 'v36.' + module, *args])


def main():
    plan = verify()
    old = str(plan['replaced_CPU_controller'])
    states = original.accounting({'replaced': int(old)})
    assert states[old]['state'].split()[0].rstrip('+') in ['CANCELLED', 'COMPLETED', 'FAILED', 'TIMEOUT']
    write(BASE / 'dispatch_adapter_execution.json', dict(utc=now(), job=os.environ['SLURM_JOB_ID'],
        adapter_plan_sha256=plan['identity_sha256'], old_controller_terminal=states[old],
        policy_training_evaluation_sources_unchanged=True,
        scope='Only structured sacct primary-job completion parsing before remaining submissions'))
    original.run = run
    original.main()


if __name__ == '__main__':
    main()
