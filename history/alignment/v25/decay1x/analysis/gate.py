"""Separate frozen reporting contract; never modify the training source map."""
from pathlib import Path
from v25.decay1x.common import ROOT, read, sha, checked

HERE = Path(__file__).resolve().parent
EV = HERE / 'evidence'


def source_gate():
    contract = checked(EV / 'source_contract.json')
    for path, expected in contract['sources'].items():
        assert sha(ROOT / path) == expected, path
    return contract
