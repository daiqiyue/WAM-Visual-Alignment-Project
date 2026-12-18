"""Independent metadata correction; reuse exact old pairs and teacher weights."""
import importlib
import json
import os
from pathlib import Path
import sys
import traceback
import torch
from v33.common import ROOT, SHARED, digest, now, sha, write
from . import probe as original

BASE = ROOT / 'alignment/v43/revision_check_v2'


def plan():
    value = json.loads((BASE.parent / 'plan_v2.json').read_text())
    assert value['identity_sha256'] == digest({k: v for k, v in value.items() if k != 'identity_sha256'})
    for name, expected in value['sources'].items():
        assert sha(ROOT / name) == expected, name
    return value


def main():
    command = sys.argv.pop(1); identity = plan()
    original.BASE = BASE
    original.ASSETS = SHARED / 'assets/cosmos_visual_alignment/v43_teacher_sensitivity/revision_check_v2'
    original.plan = plan
    if command == 'preflight':
        old = json.loads((BASE.parent / 'plan.json').read_text())
        proof = json.loads((BASE.parent / 'preflight.json').read_text())
        assert proof['status'] == 'completed' and proof['plan_sha256'] == old['identity_sha256']
        assert old['pairs'] == identity['pairs']
        expected = json.loads((ROOT / 'alignment/v6/evidence/theia_assets.json').read_text())[0]['revision']
        assert identity['teacher_revision'] == expected and len(expected) == 40
        assert expected == json.loads((ROOT / 'alignment/v38/training_plan.json').read_text())['teacher_revision']
        write(BASE / 'preflight.json', dict(status='completed', utc=now(), job=os.environ['SLURM_JOB_ID'],
            plan_sha256=identity['identity_sha256'], exact30_pair_CPU_audit_reused=True,
            original_pair_audit_sha256=sha(BASE.parent / 'preflight.json'),
            revision_taken_from_verified_assets=True, revision=expected, no_new_GPU_computation=True))
    elif command == 'probe':
        assert json.loads((BASE / 'preflight.json').read_text())['status'] == 'completed'
        try:
            with torch.no_grad(): original.main()
        except Exception:
            path = BASE / 'status.json'; value = json.loads(path.read_text()) if path.exists() else {}
            value.update(status='failed', utc=now(), error=traceback.format_exc(), new_training_updates=0, new_rollouts=0)
            write(path, value); raise
    elif command == 'analyze':
        importlib.import_module('v43.analyze').main()
    else:
        raise ValueError(command)


if __name__ == '__main__':
    main()
