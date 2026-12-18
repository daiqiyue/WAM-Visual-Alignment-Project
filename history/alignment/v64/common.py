"""Independent-C0 CSA attention qualification; source identity is immutable."""
import json
from v33.common import ROOT, SHARED, allocation, digest, now, sha, write

BASE = ROOT / 'alignment/v64'


def plan():
    value = json.loads((BASE / 'plan.json').read_text())
    assert value['identity_sha256'] == digest({k: v for k, v in value.items() if k != 'identity_sha256'})
    for name, expected in value['sources'].items():
        assert sha(ROOT / name) == expected, name
    return value


def location():
    return BASE / 'outputs/csa_smoke16_attempt0/warm_theia/seed0'
