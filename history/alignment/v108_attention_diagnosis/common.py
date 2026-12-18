import json
from pathlib import Path
from v33.common import ROOT, SHARED, sha, digest

BASE = Path(__file__).parent
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v108_attention_diagnosis'


def plan():
    value = json.loads((BASE / 'plan.json').read_text())
    assert value['identity_sha256'] == digest({k:v for k,v in value.items() if k != 'identity_sha256'})
    for path, expected in value['sources'].items():
        assert sha(ROOT / path) == expected, path
    return value
