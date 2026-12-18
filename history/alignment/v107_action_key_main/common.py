import json
from v33.common import ROOT, SHARED, sha, digest

BASE = ROOT / 'alignment/v107_action_key_main'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v107_action_key_main'


def assert_training_allowed():
    hold = BASE / 'TRAINING_HOLD.json'
    if hold.exists() and json.loads(hold.read_text()).get('active'):
        raise RuntimeError('Training held by latest user instruction; read TRAINING_HOLD.json. No admission or updates allowed.')


def plan():
    p = json.loads((BASE / 'plan.json').read_text())
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    for name, expected in p['sources'].items():
        assert sha(ROOT / name) == expected, name
    return p
