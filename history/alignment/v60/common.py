"""Immutable qualification identity; no admission of long training."""
import json
from v33.common import ROOT, SHARED, digest, now, sha, write

BASE = ROOT / 'alignment/v60'
ARMS = ['point_control', 'uniform_attention', 'kinematic_attention']


def plan():
    value = json.loads((BASE / 'plan.json').read_text())
    assert value['identity_sha256'] == digest({k: v for k, v in value.items() if k != 'identity_sha256'})
    for name, expected in value['sources'].items():
        assert sha(ROOT / name) == expected, name
    return value


def location(arm, stage):
    assert arm in ARMS and stage in ['smoke16', 'smallfit512']
    return BASE / 'outputs' / f'{arm}_{stage}_attempt0/warm_theia/seed0'
