"""Publish the small verified clean-only offset bank and trial records."""
import json
from pathlib import Path
import sys

from research_week_20261204.grasp_handoff.archive import publish

HERE = Path(__file__).resolve().parent


def run(bank, results):
    proof = json.loads((bank / 'verified.json').read_bytes())
    outcome = json.loads((results / 'verified.json').read_bytes())
    assert proof['train'] == 308 and outcome['episodes'] == 70
    files = dict(proof['assets'])
    files.update({str(Path(p).absolute()): h for p, h in outcome['source_sha256'].items()})
    assert len(files) == 20
    publish(HERE, files, 'grasp_offset_transfer_dec05', 'shared_receipt.json')


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]))
