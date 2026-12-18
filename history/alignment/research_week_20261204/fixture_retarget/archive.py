"""Publish verified fixture diagnostics within the shared storage guard."""

from pathlib import Path
import sys

from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.grasp_handoff.model import read, sha

HERE = Path(__file__).resolve().parent


def main(audit, angle):
    verify = audit/'verified.json'
    traces = audit/'traces.json'
    intervention = angle/'verified.json'
    assert sha(traces) == read(verify)['traces']
    assert sha(verify) == read(intervention)['audit_sha256']
    files = {str(p): sha(p) for p in (verify, traces, intervention, audit/'door_motion.png', audit/'door_motion.pdf')}
    publish(HERE.parent, files, 'carry_and_placement_dec05', 'fixture_diagnostic_shared_receipt.json')


if __name__ == '__main__':
    main(*(Path(p).resolve() for p in sys.argv[1:]))
