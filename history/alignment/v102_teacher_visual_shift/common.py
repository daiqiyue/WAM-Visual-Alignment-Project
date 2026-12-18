import json
from pathlib import Path
from v33.common import ROOT, SHARED, digest, sha

BASE = Path(__file__).parent
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v102_teacher_visual_shift'


def plan():
    value = json.loads((BASE / 'plan.json').read_text())
    assert value['identity_sha256'] == digest({k: v for k, v in value.items() if k != 'identity_sha256'})
    for name, expected in value['sources'].items():
        assert sha(ROOT / name) == expected, name
    return value
