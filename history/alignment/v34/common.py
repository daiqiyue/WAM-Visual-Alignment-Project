"""Independent v34 evidence, with the shared-directory storage ceiling."""
import json
import subprocess
from pathlib import Path

from v33.common import ROOT, SHARED, allocation, digest, now, sha, write

BASE = ROOT / 'alignment/v34'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v34_action_sensitive_alignment'


def storage_check(anticipated_bytes=0):
    used = int(subprocess.check_output(['du', '-sx', '-B1', str(SHARED)], text=True).split()[0])
    record = dict(utc=now(), used_bytes=used, anticipated_bytes=anticipated_bytes,
                  cap_bytes=400_000_000_000, passed=used + anticipated_bytes <= 400_000_000_000)
    with (BASE / 'storage_usage.jsonl').open('a') as stream:
        stream.write(json.dumps(record) + '\n')
    assert record['passed'], record
    return record


def load_plan(name):
    plan = json.loads((BASE / name).read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for source, expected in plan['sources'].items():
        assert sha(ROOT / source) == expected, source
    return plan
