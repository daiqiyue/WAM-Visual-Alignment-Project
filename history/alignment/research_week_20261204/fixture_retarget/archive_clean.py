"""Archive verified clean controls and original demonstrations' terminal labels."""

from pathlib import Path
import sys

from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.grasp_handoff.model import read, sha

HERE = Path(__file__).resolve().parent


def main(extra):
    with_sources = (HERE/'suffix_7574927/verified.json', extra.resolve())
    files = {str(p): sha(p) for p in (*with_sources, HERE/'moka_terminal_7574978/verified.json',
                                    HERE/'portfolio_bound.json')}
    for artifact in with_sources:
        data = read(artifact)
        assert all(sha(Path(src)) == digest for src, digest in data['sources'].items())
        assert data['new_plus_rollouts'] == 0
    publish(HERE.parent, files, 'carry_and_placement_dec05', 'fixture_clean_shared_receipt.json')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
