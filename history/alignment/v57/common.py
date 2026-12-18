"""Separate camera-development evaluation; original checkpoints remain immutable."""
import json
from v33.common import ROOT, SHARED, allocation, digest, now, sha, write

BASE = ROOT / 'alignment/v57'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v57_camera_development'
ARMS = ['baseline', 'patch', 'relation', 'cross_view', 'temporal_stage']


def load_plan():
    value = json.loads((BASE / 'evaluation_plan.json').read_text())
    assert value['identity_sha256'] == digest({k: v for k, v in value.items() if k != 'identity_sha256'})
    for name, expected in value['sources'].items():
        assert sha(ROOT / name) == expected, name
    return value
