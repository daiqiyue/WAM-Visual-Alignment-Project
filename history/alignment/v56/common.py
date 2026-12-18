"""Frozen main-trial identity; all source and data bindings are checked."""
import json
from v33.common import ROOT, SHARED, digest, now, sha, write

BASE = ROOT / 'alignment/v56'
ARMS = ['uniform_attention', 'motion_attention']
STOPS = [5000, 10000, 15000, 20000]


def execution_plan():
    value = json.loads((BASE / 'execution_plan.json').read_text())
    assert value['identity_sha256'] == digest({k: v for k, v in value.items() if k != 'identity_sha256'})
    for name, expected in value['sources'].items():
        assert sha(ROOT / name) == expected, name
    return value


def location(arm, target):
    assert arm in ARMS and target in STOPS
    return BASE / 'outputs' / f'{arm}_full{target}_attempt0/warm_theia/seed0'
