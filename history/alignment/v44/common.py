import json
from v33.common import ROOT, SHARED, allocation, digest, now, sha, write

BASE = ROOT / 'alignment/v44'
MODE = 'warm_theia'


def plan():
    value = json.loads((BASE / 'plan.json').read_text())
    assert value['identity_sha256'] == digest({k: v for k, v in value.items() if k != 'identity_sha256'})
    for name, expected in value['sources'].items():
        assert sha(ROOT / name) == expected, name
    return value


def location(arm, stage):
    return BASE / 'outputs' / f'{arm}_{stage}_attempt0' / MODE / 'seed0'
